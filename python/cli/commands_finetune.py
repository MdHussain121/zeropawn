"""`chess finetune` — fine-tune an existing checkpoint on a picked dataset.

Datasets are listed with numbers (scanning data/dataset_*), checkpoints too.
Enter one number for a single dataset, or comma-separated numbers (e.g. "1,2")
to train on a merged mix (bins are merged into a temporary directory under
data/ that is removed when the run finishes).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

import numpy as np

from python.cli.common import (
    REPO_ROOT,
    console,
    print_banner,
    print_error,
    print_info,
    print_success,
    safe_resolve,
)
from python.constants import NUM_ACTIONS, NUM_PLANES, BOARD_SIZE

_BIN_FILES = ("planes.bin", "moves.bin", "outcomes.bin", "game_ids.bin", "plies.bin")


def scan_datasets() -> list[dict]:
    """All data/dataset_* dirs that look like valid train/val bin sets."""
    out = []
    data_root = REPO_ROOT / "data"
    if not data_root.is_dir():
        return out
    for d in sorted(data_root.glob("dataset_*")):
        tr, va = d / "train", d / "val"
        if not (tr / "metadata.json").is_file() or not (va / "metadata.json").is_file():
            continue
        if not all((tr / f).is_file() for f in _BIN_FILES):
            continue
        try:
            tr_meta = json.loads((tr / "metadata.json").read_text(encoding="utf-8"))
            va_meta = json.loads((va / "metadata.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out.append(
            {
                "dir": d,
                "name": d.name,
                "train_n": int(tr_meta.get("num_samples", 0)),
                "val_n": int(va_meta.get("num_samples", 0)),
                "kind": tr_meta.get("kind", "games"),
            }
        )
    return out


def scan_checkpoints() -> list[dict]:
    from python.cli.common import get_available_checkpoints

    ckpts = get_available_checkpoints()
    ckpts.sort(key=lambda c: (c["dir"], str(c["path"].name)))
    return ckpts


def merge_datasets(
    selection: list[dict],
    merge_dir: Path,
) -> tuple[Path, Path]:
    """Concatenate bins of the selected datasets into merge_dir (train/val)."""
    from python.data.dataset_contract import SCHEMA_VERSION
    from python.data.dataset_validation import (
        CheckStatus,
        require_validated_dataset,
        validate_split,
        write_receipt,
    )

    if not selection:
        raise ValueError("merge aborted: no input datasets provided")

    if merge_dir.exists():
        if not merge_dir.is_dir():
            raise FileExistsError(f"merge aborted: {merge_dir} exists and is not a directory")
        if any(merge_dir.iterdir()):
            raise FileExistsError(
                f"merge aborted: output directory {merge_dir} already exists and is non-empty"
            )

    # Gate 1 (CB-4): Validate all input datasets and check cross-split game_id disjointness
    # before writing any merged output bytes.
    split_gates: dict[str, list[Any]] = {"train": [], "val": []}
    split_metas: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    split_game_ids: dict[str, set[int]] = {"train": set(), "val": set()}

    for ds in selection:
        for split in ("train", "val"):
            src_split = ds["dir"] / split
            gate = require_validated_dataset(src_split, consumer="merge_datasets")
            split_gates[split].append(gate)
            meta = json.loads((src_split / "metadata.json").read_text(encoding="utf-8"))
            split_metas[split].append(meta)
            gids_path = src_split / "game_ids.bin"
            if gids_path.is_file() and gids_path.stat().st_size > 0:
                gids = np.fromfile(gids_path, dtype=np.uint64)
                split_game_ids[split].update(int(x) for x in np.unique(gids))

    shared_gids = split_game_ids["train"] & split_game_ids["val"]
    if shared_gids:
        raise ValueError(
            f"merge aborted: {len(shared_gids)} game ID(s) overlap between train and val "
            "across merge inputs"
        )

    bin_specs: dict[str, tuple[Any, Any]] = {
        "planes.bin": (np.float32, lambda n: (n, NUM_PLANES, BOARD_SIZE, BOARD_SIZE)),
        "moves.bin": (np.int16, lambda n: (n,)),
        "outcomes.bin": (np.uint8, lambda n: (n,)),
        "game_ids.bin": (np.uint64, lambda n: (n,)),
        "plies.bin": (np.int16, lambda n: (n,)),
    }
    schema2_specs: dict[str, tuple[Any, Any]] = {
        "masks.bin": (np.uint8, lambda n: (n, (NUM_ACTIONS + 7) // 8)),
        "stm.bin": (np.uint8, lambda n: (n,)),
        "value_targets.bin": (np.float32, lambda n: (n, 3)),
        "policy_targets.bin": (np.float32, lambda n: (n, NUM_ACTIONS)),
        "dtz_targets.bin": (np.float32, lambda n: (n,)),
    }

    for split in ("train", "val"):
        (merge_dir / split).mkdir(parents=True, exist_ok=True)
        counts: list[int] = []
        for meta in split_metas[split]:
            n = int(meta.get("num_samples", 0))
            if n < 0:
                raise ValueError(f"merge aborted: negative num_samples ({n}) in split '{split}'")
            counts.append(n)
        total = sum(counts)

        # Optional schema-2 sidecars: every input must either carry the
        # sidecar or the merged output must drop it LOUDLY — a silent drop
        # would strip the legal-mask stream (the SLQ-05 root-cause pattern)
        # and the side-to-move record (SLQ-13) from the merged artifact.
        schema2_files: dict[str, tuple[Any, Any]] = {}
        for fname, spec in schema2_specs.items():
            inputs_with = [ds for ds in selection if (ds["dir"] / split / fname).is_file()]
            if inputs_with and len(inputs_with) != len(selection):
                raise ValueError(
                    f"merge aborted: {fname} exists on only {len(inputs_with)}/{len(selection)} "
                    f"input datasets for split '{split}' (e.g. missing in "
                    f"{[d['name'] for d in selection if d not in inputs_with][:3]}). Merging "
                    "would silently produce a dataset whose sidecar stream does not cover "
                    "all rows; rebuild the inputs with a schema-2 builder first."
                )
            if inputs_with:
                schema2_files[fname] = spec

        all_specs = {**bin_specs, **schema2_files}

        # Verify actual file byte sizes match declared num_samples before memmapping (CB-4).
        for ds, n in zip(selection, counts):
            for fname, (dtype, shape_fn) in all_specs.items():
                src = ds["dir"] / split / fname
                if not src.is_file():
                    raise FileNotFoundError(f"merge aborted: missing {src}")
                expected_bytes = int(np.prod(shape_fn(n))) * np.dtype(dtype).itemsize
                actual_bytes = src.stat().st_size
                if actual_bytes != expected_bytes:
                    raise ValueError(
                        f"merge aborted: {src} size mismatch ({actual_bytes} bytes != "
                        f"expected {expected_bytes} bytes for {n} samples)"
                    )

        # stream-copy each bin file
        for fname, (dtype, shape_fn) in all_specs.items():
            out_path = merge_dir / split / fname
            if total == 0:
                out_path.write_bytes(b"")
                continue
            out_mm = np.memmap(out_path, dtype=dtype, mode="w+", shape=shape_fn(total))
            offset = 0
            for ds, n in zip(selection, counts):
                if n == 0:
                    continue
                src = ds["dir"] / split / fname
                in_mm = np.memmap(src, dtype=dtype, mode="r", shape=shape_fn(n))
                out_mm[offset : offset + n] = in_mm[:]
                offset += n
                del in_mm
            assert offset == total, f"bin size mismatch in {fname}: {offset} != {total}"
            out_mm.flush()
            del out_mm

        # Derive kind and role from validated input datasets (CB-5).
        input_roles = {g.role.name for g in split_gates[split]}
        if len(input_roles) == 1:
            merged_role = next(iter(input_roles))
            input_kinds = {
                str(m.get("kind", "")).strip() for m in split_metas[split] if m.get("kind")
            }
            merged_kind = next(iter(input_kinds)) if len(input_kinds) == 1 else merged_role
        else:
            merged_role = "unified"
            merged_kind = "unified"

        meta = {
            "schema_version": SCHEMA_VERSION,
            "split": split,
            "kind": merged_kind,
            "role": merged_role,
            "num_samples": total,
            "planes_shape": [NUM_PLANES, BOARD_SIZE, BOARD_SIZE],
            "dtype_planes": "float32",
            "dtype_moves": "int16",
            "dtype_outcomes": "uint8",
            "dtype_game_ids": "uint64",
            "dtype_plies": "int16",
            "merged_from": [ds["name"] for ds in selection],
        }
        if "masks.bin" in schema2_files:
            meta["dtype_masks"] = "uint8-bitpacked-4672"
        if "stm.bin" in schema2_files:
            meta["dtype_stm"] = "uint8 (1 = white to move, 0 = black)"
        (merge_dir / split / "metadata.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        print(f"  merged {split}: {total:,} positions from {[ds['name'] for ds in selection]}")

    # Certify and write validation receipt for the merged dataset (ZC-123, CB-2, CB-3)
    reports = {}
    for split in ("train", "val"):
        s_dir = merge_dir / split
        if s_dir.is_dir():
            reports[split] = validate_split(
                s_dir,
                scan_planes="full",
                compute_hashes=True,
                check_build_record=False,
            )

    if any(r.has_fail for r in reports.values()):
        overall = "fail"
    elif any(r.has_skipped_required or r.has_bounded for r in reports.values()):
        overall = "incomplete"
    else:
        overall = "pass"

    write_receipt(merge_dir, reports, overall=overall)
    if overall != "pass":
        failed_details = [
            f"{sp}:{res.name}({res.status.value}): {res.detail}"
            for sp, rep in reports.items()
            for res in rep.results
            if res.status not in (CheckStatus.PASS, CheckStatus.NOT_APPLICABLE)
        ]
        raise ValueError(f"Merged dataset validation {overall}: " + "; ".join(failed_details[:5]))

    return merge_dir / "train", merge_dir / "val"


def pick_numbered(
    items: list[dict], label: str, prompt_default: str = "", multi: bool = False
) -> list[dict] | None:
    """Numbered picker. Returns selected items or None on cancel."""
    if not items:
        print_error(f"No {label} found.")
        return None
    console.print(f"\n[bold cyan]Available {label}:[/bold cyan]")
    for i, it in enumerate(items, 1):
        if label == "datasets":
            console.print(
                f"  [{i}] {it['name']:<22} train {it['train_n']:>10,} · "
                f"val {it['val_n']:>9,} · {it['kind']}"
            )
        else:
            console.print(
                f"  [{i}] {it['name']:<40} ({it['dir']}, step {it['step']}, {it['size_mb']} MB)"
            )
    mode = "one or more, comma-separated (e.g. 1,2)" if multi else "number"
    raw = console.input(
        f"[bold yellow]Select {label} ({mode}) [default {prompt_default or 1}]: [/bold yellow]"
    ).strip()
    raw = raw or (prompt_default or "1")
    picked: list[dict] = []
    for part in raw.split(","):
        part = part.strip()
        try:
            idx = int(part)
        except ValueError:
            print_error(f"Not a number: {part!r}")
            return None
        if not (1 <= idx <= len(items)):
            print_error(f"Out of range: {idx}")
            return None
        if items[idx - 1] not in picked:
            picked.append(items[idx - 1])
    if not picked:
        return None
    return picked


def run_finetune(args: argparse.Namespace) -> int:
    print_banner("ZEROPAWN FINE-TUNE", "Warm-start a checkpoint on a selected dataset")

    datasets = scan_datasets()
    ckpts = scan_checkpoints()

    # --- dataset selection (flag or interactive) ---
    if args.dataset:
        picked_ds: list[dict] | None = []
        for part in str(args.dataset).split(","):
            part_str = part.strip()
            if part_str.isdigit():
                idx = int(part_str)
                if not (1 <= idx <= len(datasets)):
                    print_error(f"--dataset {idx} out of range 1-{len(datasets)}")
                    return 1
                picked_ds.append(datasets[idx - 1])
            else:
                matched = next(
                    (
                        d
                        for d in datasets
                        if d["name"].lower() == part_str.lower()
                        or part_str.lower() in d["name"].lower()
                    ),
                    None,
                )
                if matched is None:
                    avail = ", ".join(f"'{d['name']}'" for d in datasets)
                    print_error(f"Unknown dataset '{part_str}'. Available: {avail}")
                    return 1
                if matched not in picked_ds:
                    picked_ds.append(matched)
        if picked_ds:
            console.print(
                "[bold cyan]Selected Dataset(s):[/bold cyan] "
                + ", ".join(
                    f"{d['name']} ({d['train_n']:,} samples, {d['kind']})" for d in picked_ds
                )
            )
    else:
        picked_ds = pick_numbered(datasets, "datasets", multi=True)
        if picked_ds is None:
            return 1

    # --- checkpoint selection (flag or interactive) ---
    resume_path: Optional[Path] = None
    if args.resume is not None:
        if str(args.resume).isdigit():
            idx = int(args.resume)
            if not (1 <= idx <= len(ckpts)):
                print_error(f"--resume {idx} out of range 1-{len(ckpts)}")
                return 1
            resume_path = ckpts[idx - 1]["path"]
        else:
            try:
                p = safe_resolve(args.resume)
            except (ValueError, OSError) as exc:
                print_error(f"Invalid --resume path: {exc}")
                return 1
            if not p.is_file():
                print_error(f"--resume not found: {args.resume}")
                return 1
            resume_path = p
    elif args.no_resume:
        print_info("Fine-tuning from RANDOM weights (--no-resume).")
    else:
        picked_ck = pick_numbered(ckpts, "checkpoints")
        if picked_ck is None:
            return 1
        resume_path = picked_ck[0]["path"]
    if resume_path is not None:
        console.print(f"[bold cyan]Checkpoint:[/bold cyan] {resume_path}")

    tmp_merge_ctx: Optional[tempfile.TemporaryDirectory] = None
    try:
        # --- merge if multiple datasets ---
        if len(picked_ds) > 1:
            print_info("Multiple datasets selected - merging bins (one-time copy)...")
            from python.data.dataset_contract import DatasetContractError
            from python.data.dataset_validation import verify_receipt

            tmp_merge_ctx = tempfile.TemporaryDirectory(
                dir=str(REPO_ROOT / "data"), prefix="_mix_tmp_"
            )
            merge_dir = Path(tmp_merge_ctx.name)
            try:
                tr_dir, va_dir = merge_datasets(picked_ds, merge_dir)
            except (DatasetContractError, FileNotFoundError, FileExistsError, ValueError) as exc:
                print_error(f"Dataset merge failed: {exc}")
                return 1
            ok, reasons, _ = verify_receipt(merge_dir)
            if not ok:
                print_error(f"Merged dataset receipt validation failed: {reasons}")
                return 1
        else:
            from python.data.dataset_contract import DatasetContractError
            from python.data.dataset_validation import require_validated_dataset

            tr_dir = picked_ds[0]["dir"] / "train"
            va_dir = picked_ds[0]["dir"] / "val"
            for split_dir in (tr_dir, va_dir):
                try:
                    require_validated_dataset(split_dir, consumer="zeropawn finetune")
                except (DatasetContractError, FileNotFoundError) as exc:
                    print_error(f"Dataset validation failed for {split_dir}: {exc}")
                    return 1

        if int(args.batch_size) <= 0:
            print_error(f"--batch-size must be > 0, got {args.batch_size}")
            return 1
        if float(args.lr) <= 0:
            print_error(f"--lr must be > 0, got {args.lr}")
            return 1
        if int(args.epochs) <= 0:
            print_error(f"--epochs must be > 0, got {args.epochs}")
            return 1
        if int(args.warmup_steps) < 0:
            print_error(f"--warmup-steps must be >= 0, got {args.warmup_steps}")
            return 1

        # --- train ---
        from python.train.train_supervised import train_supervised

        ckpt_dir = REPO_ROOT / "models" / "checkpoints_finetune"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        from python.common.artifacts import ProductionWriteTicket

        # This command is a production launcher for the finetune tree; the ticket
        # records the destination it is authorized to write (audit CKP-04).
        ticket = ProductionWriteTicket.issue_for_launcher(
            "zeropawn finetune", reason=f"checkpoint_dir={ckpt_dir}"
        )
        try:
            metrics = train_supervised(
                train_dir=str(tr_dir),
                val_dir=str(va_dir),
                batch_size=int(args.batch_size),
                base_lr=float(args.lr),
                warmup_steps=int(args.warmup_steps),
                epochs=int(args.epochs),
                max_steps=args.steps,
                checkpoint_dir=str(ckpt_dir),
                log_dir=str(REPO_ROOT / "runs" / "finetune"),
                resume_path=str(resume_path) if resume_path else None,
                resume_weights_only=True,
                gpu_budget_gb=args.gpu_budget,
                num_workers=int(args.workers),
                gpu_resident=not args.no_gpu_resident,
                # SA5-03: forward the seed so the finetune path's DataLoader shuffle
                # and weighted samplers are reproducible (None = unseeded, legacy).
                seed=getattr(args, "seed", None),
                artifact_ticket=ticket,
            )
        except (RuntimeError, OSError, ValueError, TypeError, KeyError) as exc:
            print_error(
                f"Fine-tune failed: {exc}\n"
                "  Likely cause: invalid checkpoint, OOM, or incompatible dataset.\n"
                "  Try: lower --batch-size, verify --resume checkpoint, or pass --no-gpu-resident."
            )
            return 1
        print_success(
            f"Fine-tune done. val_loss={metrics.get('total_loss', float('nan')):.4f} "
            f"-> checkpoints in {ckpt_dir}"
        )
        return 0
    finally:
        if tmp_merge_ctx is not None:
            tmp_merge_ctx.cleanup()


def register_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "finetune",
        aliases=["ft"],
        help="Fine-tune a checkpoint on a numbered dataset (tactics / elite2500 / mix).",
    )
    parser.add_argument(
        "--dataset",
        "-d",
        type=str,
        default=None,
        help="Dataset number(s), comma-separated (e.g. 2 or 1,2). Omit to pick interactively.",
    )
    parser.add_argument(
        "--resume",
        "-r",
        type=str,
        default=None,
        help="Checkpoint number (from the numbered list) or path (all-digit values are treated as list indices).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        default=False,
        help="Skip checkpoint selection: fine-tune from random weights.",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--steps", "--max-steps", dest="steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Peak LR (default 1e-4 = 1/10 of base supervised LR).",
    )
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="DataLoader workers for CPU loading (default 0: "
        "Windows-safe; >0 often breaks on spawn).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed for reproducible batch sampling (SA5-03; default: None = unseeded).",
    )
    parser.add_argument(
        "--gpu-budget",
        type=float,
        default=None,
        help="Cap GPU-resident dataset cache in GB (rest spills to RAM). "
        "Set ~5.0 on 8GB cards for large mixes. Default: auto.",
    )
    parser.add_argument("--no-gpu-resident", action="store_true", default=False)
    parser.set_defaults(func=run_finetune)


def main() -> int:
    # Standalone entry (`python -m python.cli.commands_finetune`, audit
    # 2026-11-28 w4b NEW-BUG-2): register_parser expects a subparsers action
    # (it calls subparsers.add_parser("finetune", ...)), so a bare
    # ArgumentParser crashed with AttributeError before parsing. Provide the
    # subparsers action it expects.
    parser = argparse.ArgumentParser(prog="finetune")
    subparsers = parser.add_subparsers(dest="command")
    register_parser(subparsers)
    args = parser.parse_args()
    if not hasattr(args, "func"):
        parser.print_help()
        return 1
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
