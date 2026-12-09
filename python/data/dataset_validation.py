"""Layered, fail-closed dataset validation with tamper-evident receipts.

Validation is split into four layers (audit F-04):

- **Layer A — structural integrity**: required files, exact byte sizes
  (trailing bytes fail), record counts, schema/dtype declarations.
- **Layer B — semantic integrity**: outcome-label domains, move-index range,
  plane finiteness/range, value/policy target validity, and the role rule: a
  dataset consumed in a role that requires WDL labels must not consist solely
  of masked (``OUTCOME_UNAVAILABLE``) targets.
- **Layer C — provenance and artifact identity**: exact SHA-256 of every
  array, build-record agreement, manifest/split-count agreement, bound into a
  receipt that later consumers re-verify so the bytes loaded are the bytes
  validated.
- **Layer D — split and leakage integrity**: exhaustive source/group-ID
  disjointness and exhaustive-or-bounded encoded-state overlap with explicit
  coverage reporting. A check that cannot complete is reported as such and
  prevents any definitive "disjoint" claim.

Failure philosophy: every check reports PASS / FAIL / BOUNDED / SKIPPED with
detail; an overall result is ``pass`` only when every executed check passed
and none were skipped, and ``incomplete`` when required checks could not run.
Nothing defaults to PASS.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from python.constants import NUM_ACTIONS
from python.data.dataset_contract import (
    BUILD_RECORD_NAME,
    CURRENT_SCHEMA_VERSION,
    MASK_PACKED_BYTES,
    OUTCOME_UNAVAILABLE,
    PLANES_SHAPE,
    RECEIPT_NAME,
    RECEIPT_VERSION,
    REQUIRED_ARRAYS,
    SCHEMA_VERSION,
    DatasetContractError,
    DatasetRole,
    classify_role,
    file_identity,
    identity_matches,
    role_by_name,
    sha256_file,
)

logger = logging.getLogger(__name__)

# masks.bin (audit SA2-01) is an optional array like the target files: when
# present it is size-checked, hashed, and bound into the validation receipt.
# Unlike the other optional arrays its exact byte size is not itemsize-scaled,
# so _array_num_bytes special-cases it.
# plies_left.bin (audit S11-F02, ADP-13) is likewise optional-but-gated: when
# present it is size-checked, hashed, and bound into the receipt like every
# other per-sample stream.
ARRAY_DTYPES: Dict[str, str] = {
    "planes.bin": "float32",
    "moves.bin": "int16",
    "outcomes.bin": "uint8",
    "game_ids.bin": "uint64",
    "plies.bin": "int16",
    "value_targets.bin": "float32",
    "policy_targets.bin": "float32",
    "dtz_targets.bin": "float32",
    "masks.bin": "uint8",
    "stm.bin": "uint8",
    "plies_left.bin": "int16",
}


def _array_num_bytes(name: str, num_samples: int) -> int:
    itemsize = np.dtype(ARRAY_DTYPES[name]).itemsize
    if name == "planes.bin":
        return num_samples * PLANES_SHAPE[0] * PLANES_SHAPE[1] * PLANES_SHAPE[2] * itemsize
    if name == "value_targets.bin":
        return num_samples * 3 * itemsize
    if name == "policy_targets.bin":
        return num_samples * NUM_ACTIONS * itemsize
    if name == "masks.bin":
        return num_samples * MASK_PACKED_BYTES
    return num_samples * itemsize


class CheckStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    BOUNDED = "bounded"
    SKIPPED = "skipped"
    NOT_APPLICABLE = "not_applicable"


@dataclass
class CheckResult:
    name: str
    status: CheckStatus
    detail: str = ""
    coverage: Optional[str] = None  # e.g. "full (2490528 rows)" or "first 20000 rows"
    data: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "name": self.name,
            "status": self.status.value,
            "detail": self.detail,
        }
        if self.coverage:
            out["coverage"] = self.coverage
        if self.data:
            out["data"] = self.data
        return out


@dataclass
class ValidationReport:
    dataset_dir: str
    role: Optional[str]
    results: List[CheckResult] = field(default_factory=list)
    file_identities: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    label_stats: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def add(self, result: CheckResult) -> CheckResult:
        self.results.append(result)
        return result

    @property
    def has_fail(self) -> bool:
        return any(r.status == CheckStatus.FAIL for r in self.results)

    @property
    def has_skipped_required(self) -> bool:
        return any(r.status == CheckStatus.SKIPPED for r in self.results)

    @property
    def has_bounded(self) -> bool:
        return any(r.status == CheckStatus.BOUNDED for r in self.results)

    @property
    def overall(self) -> str:
        if self.has_fail:
            return "fail"
        if self.has_skipped_required or self.has_bounded:
            return "incomplete"
        return "pass"

    @property
    def is_definitive(self) -> bool:
        """True when every executed check completed (no bounded/skipped checks)."""
        return not (self.has_skipped_required or self.has_bounded)

    def summary_line(self) -> str:
        counts = {s.value: 0 for s in CheckStatus}
        for r in self.results:
            counts[r.status.value] += 1
        return f"overall={self.overall} definitive={self.is_definitive} checks={counts}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset_dir": self.dataset_dir,
            "role": self.role,
            "overall": self.overall,
            "definitive": self.is_definitive,
            "summary": self.summary_line(),
            "label_stats": self.label_stats,
            "checks": [r.to_dict() for r in self.results],
        }


# ────────────────────────────────────────────────────────────────────────────
# Layer A + B: per-split structural and semantic validation
# ────────────────────────────────────────────────────────────────────────────


def _read_metadata(split_dir: Path) -> Tuple[Optional[Dict[str, Any]], Optional[CheckResult]]:
    meta_path = split_dir / "metadata.json"
    if not meta_path.is_file():
        return None, CheckResult("metadata_present", CheckStatus.FAIL, f"missing {meta_path}")
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    except Exception as e:
        return None, CheckResult(
            "metadata_parse", CheckStatus.FAIL, f"malformed metadata.json: {e}"
        )
    return metadata, None


def validate_split(
    split_dir: Path,
    role: Optional[DatasetRole] = None,
    scan_planes: str = "bounded",
    plane_scan_rows: int = 20000,
    compute_hashes: bool = True,
    check_build_record: bool = True,
) -> ValidationReport:
    """Run Layers A-C against one split directory.

    Args:
        scan_planes: "off" (skip plane value checks), "bounded" (first
            ``plane_scan_rows`` rows), or "full" (every row).
        compute_hashes: compute exact SHA-256 for every array file (required
            for receipts; disable only for quick structural feedback).
    """
    split_dir = Path(split_dir)
    report = ValidationReport(dataset_dir=str(split_dir), role=role.name if role else None)

    metadata, meta_err = _read_metadata(split_dir)
    if meta_err is not None:
        report.add(meta_err)
        return report
    assert metadata is not None

    # Role resolution (Layer B contract, role never inferred from path names)
    resolved_role = role or classify_role(metadata)
    report.add(
        CheckResult(
            "role_declared",
            CheckStatus.PASS if resolved_role else CheckStatus.SKIPPED,
            detail=(
                f"role={resolved_role.name}" if resolved_role else "metadata declares no known role"
            ),
        )
    )

    # ── Layer A: structural ──────────────────────────────────────────────
    try:
        num_samples = int(metadata["num_samples"])
        if num_samples < 0:
            report.add(CheckResult("num_samples_valid", CheckStatus.FAIL, f"invalid num_samples: {num_samples}"))
            return report
    except (KeyError, TypeError, ValueError) as e:
        report.add(CheckResult("num_samples_valid", CheckStatus.FAIL, f"invalid num_samples: {e}"))
        return report

    shape = metadata.get("planes_shape", list(PLANES_SHAPE))
    if tuple(shape) != PLANES_SHAPE:
        report.add(
            CheckResult(
                "schema_planes_shape",
                CheckStatus.FAIL,
                f"planes_shape {shape} != {list(PLANES_SHAPE)}",
            )
        )

    declared_schema = metadata.get("schema_version")
    if declared_schema is None:
        report.add(
            CheckResult(
                "schema_version",
                CheckStatus.FAIL,
                "metadata missing required schema_version field",
            )
        )
    elif str(declared_schema) != SCHEMA_VERSION:
        report.add(
            CheckResult(
                "schema_version",
                CheckStatus.FAIL,
                f"metadata schema_version {declared_schema!r} != current {SCHEMA_VERSION!r}",
            )
        )
    else:
        report.add(
            CheckResult(
                "schema_version",
                CheckStatus.PASS,
                f"schema_version={declared_schema}",
            )
        )

    present_files: Dict[str, int] = {}
    for name in REQUIRED_ARRAYS + tuple(n for n in ARRAY_DTYPES if n not in REQUIRED_ARRAYS):
        path = split_dir / name
        if not path.is_file():
            if name in REQUIRED_ARRAYS:
                report.add(
                    CheckResult(
                        f"file_present:{name}",
                        CheckStatus.FAIL,
                        f"required file {name} is missing from {split_dir}",
                    )
                )
            continue
        expected = _array_num_bytes(name, num_samples)
        actual = path.stat().st_size
        present_files[name] = actual
        if actual != expected:
            kind = "truncated or trailing data" if actual != expected else "ok"
            report.add(
                CheckResult(
                    f"exact_size:{name}",
                    CheckStatus.FAIL,
                    f"expected {expected} bytes for {num_samples} samples, found {actual} ({kind})",
                )
            )
        else:
            report.add(
                CheckResult(
                    f"exact_size:{name}",
                    CheckStatus.PASS,
                    f"{actual} bytes",
                )
            )

    # Audit SA2-01: masks.bin is part of the validated artifact set whenever
    # it is present (the loaders consume it by existence). A split whose
    # metadata declares a packed legal-mask stream but whose masks.bin is
    # missing would be loaded silently WITHOUT legal masks — fail closed here.
    if (
        "dtype_masks" in metadata or "masks_shape" in metadata
    ) and "masks.bin" not in present_files:
        report.add(
            CheckResult(
                "masks_stream_present",
                CheckStatus.FAIL,
                "metadata declares a packed legal-mask stream (dtype_masks/masks_shape) "
                f"but masks.bin is missing from {split_dir}; consumers would silently "
                "train without legal-action masking",
            )
        )
    
    if report.has_fail:
        # Structural failures invalidate every later layer.
        return report

    # ── Layer C (part 1): artifact identity ──────────────────────────────
    if compute_hashes:
        for name, size in present_files.items():
            path = split_dir / name
            report.file_identities[name] = file_identity(path)
        report.add(
            CheckResult(
                "artifact_hashes",
                CheckStatus.PASS,
                f"sha256 computed for {len(report.file_identities)} files",
            )
        )

    # ── Layer B: semantic ────────────────────────────────────────────────
    outcomes = np.fromfile(split_dir / "outcomes.bin", dtype=np.uint8)
    moves = np.fromfile(split_dir / "moves.bin", dtype=np.int16)
    plies = np.fromfile(split_dir / "plies.bin", dtype=np.int16)

    if resolved_role is None:
        report.add(
            CheckResult(
                "outcome_domain",
                CheckStatus.NOT_APPLICABLE,
                "role unresolved; outcome domain check not applicable",
                data={"histogram": _value_histogram(outcomes)},
            )
        )
    else:
        valid_outcomes = resolved_role.valid_outcomes
        bad_outcomes = np.sort(np.unique(outcomes[~np.isin(outcomes, valid_outcomes)]))
        report.add(
            CheckResult(
                "outcome_domain",
                CheckStatus.PASS if bad_outcomes.size == 0 else CheckStatus.FAIL,
                (
                    "all outcomes within role domain"
                    if bad_outcomes.size == 0
                    else f"invalid outcome values {bad_outcomes.tolist()} not in role domain {valid_outcomes}"
                ),
                data={"histogram": _value_histogram(outcomes)},
            )
        )

    out_of_range_moves = int(((moves < 0) | (moves >= NUM_ACTIONS)).sum())
    report.add(
        CheckResult(
            "move_index_range",
            CheckStatus.PASS if out_of_range_moves == 0 else CheckStatus.FAIL,
            (
                f"all {moves.size} move indices within [0, {NUM_ACTIONS})"
                if out_of_range_moves == 0
                else f"{out_of_range_moves} move indices outside [0, {NUM_ACTIONS})"
            ),
        )
    )

    negative_plies = int((plies < 0).sum())
    report.add(
        CheckResult(
            "plies_nonnegative",
            CheckStatus.PASS if negative_plies == 0 else CheckStatus.FAIL,
            f"{negative_plies} negative ply values",
        )
    )

    # Audit S11-F02 (ADP-13): when the optional MLH target stream is present,
    # its value domain is {-1 (unknown sentinel)} ∪ [0, inf). Anything below
    # the sentinel is corruption that would train the moves-left head on
    # garbage; the exact-size gate above already covers truncation/trailing
    # bytes and the receipt binds the bytes.
    plies_left_path = split_dir / "plies_left.bin"
    if plies_left_path.is_file() and num_samples > 0:
        plies_left_vals = np.fromfile(plies_left_path, dtype=np.int16)
        bad_plies_left = int((plies_left_vals < -1).sum())
        report.add(
            CheckResult(
                "plies_left_domain",
                CheckStatus.PASS if bad_plies_left == 0 else CheckStatus.FAIL,
                (
                    f"all {plies_left_vals.size} plies_left values >= -1 (record-v3 sentinel)"
                    if bad_plies_left == 0
                    else f"{bad_plies_left} plies_left values below the -1 sentinel"
                ),
            )
        )

    # Role-vs-labels rule: WDL-required roles cannot consist only of masked rows.
    n_masked = int((outcomes == OUTCOME_UNAVAILABLE).sum())
    n_wdl = int(outcomes.size - n_masked)
    masked_frac = n_masked / max(1, outcomes.size)
    report.label_stats[split_dir.name] = {
        "rows": int(outcomes.size),
        "masked": n_masked,
        "wdl_labelled": n_wdl,
        "masked_fraction": round(masked_frac, 6),
    }
    if resolved_role is not None and resolved_role.requires_wdl_labels and n_wdl == 0 and outcomes.size > 0:
        report.add(
            CheckResult(
                "role_label_availability",
                CheckStatus.FAIL,
                (
                    f"role {resolved_role.name} requires WDL labels but all "
                    f"{outcomes.size} outcomes are masked (255); this artifact provides no "
                    "value supervision and must not be consumed as WDL-supervised data"
                ),
            )
        )
    elif resolved_role is not None and resolved_role.requires_wdl_labels and n_wdl == 0 and outcomes.size == 0:
        report.add(
            CheckResult(
                "role_label_availability",
                CheckStatus.PASS,
                "empty split, no labels required",
            )
        )
    elif resolved_role is None:
        report.add(
            CheckResult(
                "role_label_availability",
                CheckStatus.NOT_APPLICABLE,
                f"role unresolved; masked_fraction={masked_frac:.4f} ({n_masked} masked / {n_wdl} WDL-labelled)",
            )
        )
    else:
        report.add(
            CheckResult(
                "role_label_availability",
                CheckStatus.PASS,
                f"masked_fraction={masked_frac:.4f} ({n_masked} masked / {n_wdl} WDL-labelled)",
            )
        )

    # Optional target files: exact size already checked; validate content.
    vt_path = split_dir / "value_targets.bin"
    if vt_path.is_file() and num_samples > 0:
        vt = np.memmap(vt_path, dtype=np.float32, mode="r", shape=(num_samples, 3))
        report.add(_check_value_targets(vt))
    pt_path = split_dir / "policy_targets.bin"
    if pt_path.is_file() and num_samples > 0:
        pt = np.memmap(pt_path, dtype=np.float32, mode="r", shape=(num_samples, NUM_ACTIONS))
        report.add(_check_policy_targets(pt, num_samples))
    dtz_path = split_dir / "dtz_targets.bin"
    if dtz_path.is_file() and num_samples > 0:
        dtz = np.memmap(dtz_path, dtype=np.float32, mode="r", shape=(num_samples,))
        report.add(_check_dtz_targets(dtz, num_samples))

    # Planes: finiteness and [0, 1] range with explicit coverage.
    if scan_planes != "off" and num_samples > 0:
        report.add(
            _check_planes(
                split_dir / "planes.bin",
                num_samples,
                scan_mode=scan_planes,
                scan_rows=plane_scan_rows,
            )
        )
    elif scan_planes != "off":
        report.add(
            CheckResult(
                "planes_numeric_range",
                CheckStatus.PASS,
                "empty split; plane scan N/A",
            )
        )
    else:
        report.add(
            CheckResult(
                "planes_numeric_range",
                CheckStatus.SKIPPED,
                "plane value scan disabled by caller",
            )
        )

    # ── Layer C (part 2): build-record agreement ─────────────────────────
    if check_build_record:
        report.add(_check_build_record(split_dir, report.file_identities, num_samples))

    return report


def _value_histogram(arr: np.ndarray, max_values: int = 16) -> Dict[str, int]:
    values, counts = np.unique(arr, return_counts=True)
    return {str(int(v)): int(c) for v, c in zip(values[:max_values], counts[:max_values])}


def _check_planes(
    planes_path: Path, num_samples: int, scan_mode: str, scan_rows: int
) -> CheckResult:
    n_check = num_samples if scan_mode == "full" else min(scan_rows, num_samples)
    mm = np.memmap(planes_path, dtype=np.float32, mode="r", shape=(num_samples, *PLANES_SHAPE))
    bad_finite = 0
    bad_range = 0
    try:
        chunk = max(1, min(4096, n_check))
        for start in range(0, n_check, chunk):
            block = np.asarray(mm[start : min(start + chunk, n_check)], dtype=np.float32)
            if not np.isfinite(block).all():
                bad_finite += int((~np.isfinite(block)).sum())
            bad_range += int(((block < 0.0) | (block > 1.0)).sum())
    finally:
        try:
            mm._mmap.close()  # type: ignore[attr-defined]
        except Exception:
            pass
    coverage = (
        f"full ({n_check} rows)"
        if n_check == num_samples
        else f"first {n_check} of {num_samples} rows"
    )
    status = CheckStatus.PASS if (bad_finite == 0 and bad_range == 0) else CheckStatus.FAIL
    if scan_mode == "bounded":
        status = CheckStatus.BOUNDED if status == CheckStatus.PASS else status
    return CheckResult(
        "planes_numeric_range",
        status,
        f"non-finite values: {bad_finite}, out-of-range [0,1] values: {bad_range}",
        coverage=coverage,
    )


def _check_prob_targets(
    mm: np.memmap, check_name: str, block_size: int, tol: float = 1e-3
) -> CheckResult:
    """Validate probability target rows: finite, non-negative, and masked-zero or summing to 1."""
    bad_finite = 0
    bad_neg = 0
    bad_rows = 0
    n = mm.shape[0]
    try:
        for start in range(0, n, block_size):
            block = np.asarray(mm[start : min(start + block_size, n)], dtype=np.float32)
            if not np.isfinite(block).all():
                bad_finite += int((~np.isfinite(block)).sum())
            if (block < 0.0).any():
                bad_neg += int((block < 0.0).sum())
            row_sum = block.sum(axis=1)
            is_zero = np.all(block == 0.0, axis=1)
            bad_rows += int((~is_zero & (np.abs(row_sum - 1.0) > tol)).sum())
    finally:
        try:
            mm._mmap.close()  # type: ignore[attr-defined]
        except Exception:
            pass
    ok = bad_finite == 0 and bad_neg == 0 and bad_rows == 0
    return CheckResult(
        check_name,
        CheckStatus.PASS if ok else CheckStatus.FAIL,
        f"non-finite: {bad_finite}, negative: {bad_neg}, rows neither masked-zero nor summing to 1: {bad_rows}",
        coverage=f"full ({n} rows)",
    )


def _check_value_targets(vt: np.memmap, tol: float = 1e-3) -> CheckResult:
    return _check_prob_targets(vt, "value_targets_valid", block_size=65536, tol=tol)


def _check_policy_targets(pt: np.memmap, num_samples: int, tol: float = 1e-3) -> CheckResult:
    return _check_prob_targets(pt, "policy_targets_valid", block_size=4096, tol=tol)


def _check_dtz_targets(dtz: np.memmap, num_samples: int) -> CheckResult:
    """Validate DTZ targets: reject all-NaN placeholder artifacts claiming DTZ supervision (SY-04)."""
    block_size = 4096
    n = dtz.shape[0]
    total_nan = 0
    total_finite = 0
    try:
        for start in range(0, n, block_size):
            block = np.asarray(dtz[start : min(start + block_size, n)], dtype=np.float32)
            total_nan += int(np.isnan(block).sum())
            total_finite += int(np.isfinite(block).sum())
    finally:
        if hasattr(dtz, "_mmap") and dtz._mmap is not None:
            try:
                dtz._mmap.close()
            except (AttributeError, ValueError, OSError):
                pass

    if total_finite == 0:
        return CheckResult(
            "dtz_targets_valid",
            CheckStatus.FAIL,
            f"dtz_targets.bin contains all-NaN entries ({n} samples); DTZ supervision unavailable or falsely advertised",
            coverage=f"full ({n} rows)",
        )
    return CheckResult(
        "dtz_targets_valid",
        CheckStatus.PASS,
        f"valid DTZ targets present ({total_finite} finite, {total_nan} nan)",
        coverage=f"full ({n} rows)",
    )


def _check_build_record(
    split_dir: Path, file_identities: Dict[str, Dict[str, Any]], num_samples: int
) -> CheckResult:
    """Layer C: verify the build record's output hashes match the current bytes."""
    root = split_dir.parent if split_dir.name in ("train", "val", "test") else split_dir
    record_path = root / BUILD_RECORD_NAME
    if not record_path.is_file():
        # Legacy artifact without a build record: SKIPPED forces overall="incomplete",
        # so verify_receipt / require_validated_dataset will reject certification
        # unless allow_uncertified=True.
        return CheckResult(
            "build_record_agreement",
            CheckStatus.SKIPPED,
            f"no {BUILD_RECORD_NAME} at {root}; artifact provenance is not reproducible",
        )
    try:
        with open(record_path, "r", encoding="utf-8") as f:
            record = json.load(f)
    except Exception as e:
        return CheckResult(
            "build_record_agreement", CheckStatus.FAIL, f"malformed build record: {e}"
        )

    outputs = record.get("outputs", {})
    split_key = split_dir.name if split_dir.name in ("train", "val", "test") else ""
    split_outputs = outputs.get(split_key, {}) if split_key else outputs
    if not isinstance(split_outputs, dict) or not split_outputs:
        return CheckResult(
            "build_record_agreement",
            CheckStatus.FAIL,
            f"build record has no output hashes for split '{split_key or 'root'}'",
        )
    mismatches = []
    for name, ident in split_outputs.items():
        path = split_dir / name
        expected_hash = ident.get("sha256") if isinstance(ident, dict) else ident
        if not path.is_file():
            mismatches.append(f"{name}: file missing")
            continue
        actual = file_identities.get(name, {}).get("sha256") or sha256_file(path)
        if expected_hash and actual != expected_hash:
            mismatches.append(
                f"{name}: sha256 {actual[:12]}… != build record {str(expected_hash)[:12]}…"
            )
    if mismatches:
        return CheckResult(
            "build_record_agreement",
            CheckStatus.FAIL,
            "current bytes differ from build record: " + "; ".join(mismatches[:8]),
        )
    return CheckResult(
        "build_record_agreement",
        CheckStatus.PASS,
        f"all {len(split_outputs)} recorded output hashes match current bytes",
    )


# ────────────────────────────────────────────────────────────────────────────
# Layer D: split integrity
# ────────────────────────────────────────────────────────────────────────────


def _plane_row_hashes(
    planes_path: Path, num_samples: int, limit: Optional[int]
) -> Tuple[Dict[bytes, List[int]], int]:
    """Row-wise MD5 of serialized plane records. Returns (hash -> row indices, rows hashed)."""
    n = num_samples if limit is None else min(limit, num_samples)
    if n <= 0:
        return {}, 0
    mm = np.memmap(planes_path, dtype=np.float32, mode="r", shape=(num_samples, *PLANES_SHAPE))
    hashes: Dict[bytes, List[int]] = {}
    chunk = 2048
    try:
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            block = np.ascontiguousarray(mm[start:end])
            for offset in range(end - start):
                digest = hashlib.md5(block[offset].tobytes()).digest()
                hashes.setdefault(digest, []).append(start + offset)
    finally:
        try:
            mm._mmap.close()  # type: ignore[attr-defined]
        except Exception:
            pass
    return hashes, n


def check_split_integrity(
    train_dir: Path,
    val_dir: Path,
    exhaustive_states: bool = True,
    max_bounded_rows: int = 2000,
    test_dir: Optional[Path] = None,
) -> List[CheckResult]:
    """Layer D between splits: group-ID disjointness + encoded-state overlap.

    Checks the train/val pair, plus train/test and val/test when a test split
    is provided (audit SLQ-09: an independent test split must be disjoint from
    both). Returns check results only; callers decide exit codes. State overlap
    is classified into same-target and conflicting-target duplicates. When
    ``exhaustive_states`` is False only the first ``max_bounded_rows`` rows of
    each split are compared and the result is BOUNDED, never "disjoint".
    """
    results: List[CheckResult] = []
    pairs: List[Tuple[str, Path, Path]] = [("val", train_dir, val_dir)]
    if test_dir is not None:
        pairs.append(("test", train_dir, test_dir))
        pairs.append(("test-vs-val", val_dir, test_dir))
    hash_cache: Dict[Path, Tuple[Dict[bytes, List[int]], int]] = {}
    for label, a_dir, b_dir in pairs:
        results.extend(
            _check_pair_integrity(
                a_dir,
                b_dir,
                exhaustive_states=exhaustive_states,
                max_bounded_rows=max_bounded_rows,
                _hash_cache=hash_cache,
            )
        )
    return results


def _check_pair_integrity(
    a_dir: Path,
    b_dir: Path,
    exhaustive_states: bool,
    max_bounded_rows: int,
    _hash_cache: Optional[Dict[Path, Tuple[Dict[bytes, List[int]], int]]] = None,
) -> List[CheckResult]:
    """Layer D for one split pair: group-ID disjointness + encoded-state overlap."""
    results: List[CheckResult] = []
    a_dir, b_dir = Path(a_dir), Path(b_dir)
    a_label, b_label = a_dir.name or "a", b_dir.name or "b"

    ids_ok = True
    id_sets: List[Tuple[str, set[int]]] = []
    for label, d in ((a_label, a_dir), (b_label, b_dir)):
        p = d / "game_ids.bin"
        if not p.is_file():
            results.append(
                CheckResult(
                    "group_ids_present",
                    CheckStatus.FAIL,
                    f"{label} split is missing game_ids.bin; source/group disjointness cannot be checked",
                )
            )
            ids_ok = False
        else:
            ids = np.fromfile(p, dtype=np.uint64)
            id_sets.append((label, set(int(x) for x in np.unique(ids))))
    if ids_ok:
        a_ids, b_ids = id_sets[0][1], id_sets[1][1]
        shared = a_ids & b_ids
        results.append(
            CheckResult(
                "group_id_disjointness",
                CheckStatus.FAIL if shared else CheckStatus.PASS,
                (
                    f"{len(shared)} group IDs shared across splits"
                    if shared
                    else f"0 shared group IDs ({a_label} {len(a_ids):,}, {b_label} {len(b_ids):,} unique)"
                ),
                coverage="exhaustive (all rows)",
            )
        )

    a_meta, err_a = _read_metadata(a_dir)
    b_meta, err_b = _read_metadata(b_dir)
    if err_a or err_b or a_meta is None or b_meta is None:
        results.append(
            CheckResult(
                "encoded_state_overlap",
                CheckStatus.FAIL,
                "metadata unreadable; state overlap check cannot run",
            )
        )
        return results

    a_n = int(a_meta["num_samples"])
    b_n = int(b_meta["num_samples"])
    limit = None if exhaustive_states else max_bounded_rows

    def _get_hashes(split_dir: Path, n_samples: int) -> Tuple[Dict[bytes, List[int]], int]:
        if _hash_cache is not None:
            key = split_dir.resolve()
            cached = _hash_cache.get(key)
            if cached is None:
                cached = _plane_row_hashes(split_dir / "planes.bin", n_samples, limit)
                _hash_cache[key] = cached
            return cached
        return _plane_row_hashes(split_dir / "planes.bin", n_samples, limit)

    a_hashes, n_a = _get_hashes(a_dir, a_n)
    b_hashes, n_b = _get_hashes(b_dir, b_n)

    shared_keys = set(a_hashes) & set(b_hashes)
    same_target = 0
    conflicts: List[Dict[str, Any]] = []
    a_moves = np.fromfile(a_dir / "moves.bin", dtype=np.int16)
    b_moves = np.fromfile(b_dir / "moves.bin", dtype=np.int16)
    for key in shared_keys:
        a_rows = a_hashes[key]
        b_rows = b_hashes[key]
        a_targets = {int(a_moves[r]) for r in a_rows}
        b_targets = {int(b_moves[r]) for r in b_rows}
        if len(a_targets) == 1 and a_targets == b_targets:
            same_target += 1
        else:
            conflicts.append(
                {
                    "state_md5": key.hex(),
                    "a_rows": a_rows[:4],
                    "b_rows": b_rows[:4],
                    "a_move": int(a_moves[a_rows[0]]),
                    "b_move": int(b_moves[b_rows[0]]),
                    "a_moves_set": sorted(a_targets),
                    "b_moves_set": sorted(b_targets),
                }
            )
    within_a_dupes = sum(len(v) - 1 for v in a_hashes.values() if len(v) > 1)
    within_b_dupes = sum(len(v) - 1 for v in b_hashes.values() if len(v) > 1)

    if exhaustive_states:
        status = CheckStatus.FAIL if shared_keys else CheckStatus.PASS
        coverage = f"exhaustive ({a_label} {n_a:,} rows, {b_label} {n_b:,} rows)"
        detail = (
            f"{len(shared_keys)} encoded states cross the {a_label}/{b_label} boundary "
            f"(same-target: {same_target}, conflicting-target: {len(conflicts)}); "
            f"within-split duplicate rows: {a_label} {within_a_dupes:,}, {b_label} {within_b_dupes:,}"
            if shared_keys
            else (
                f"0 cross-split encoded states ({a_label}/{b_label}); within-split duplicate rows: "
                f"{a_label} {within_a_dupes:,}, {b_label} {within_b_dupes:,}"
            )
        )
    else:
        status = CheckStatus.BOUNDED if not shared_keys else CheckStatus.FAIL
        coverage = (
            f"first {n_a:,} of {a_n:,} {a_label} rows, first {n_b:,} of {b_n:,} {b_label} rows"
        )
        detail = (
            f"{len(shared_keys)} encoded states overlap in the bounded prefix "
            f"(same-target: {same_target}, conflicting-target: {len(conflicts)}); "
            "NOT an exhaustive result — a disjoint claim cannot be made"
        )
    result = CheckResult("encoded_state_overlap", status, detail, coverage=coverage)
    if conflicts:
        result.data["conflicts"] = conflicts[:20]
    results.append(result)
    return results


# ────────────────────────────────────────────────────────────────────────────
# Receipts: bind a validation result to exact bytes
# ────────────────────────────────────────────────────────────────────────────


def write_receipt(
    dataset_dir: Path,
    reports: Dict[str, ValidationReport],
    overall: str,
    out_path: Optional[Path] = None,
) -> Path:
    """Write a validation receipt binding results to exact file identities."""
    from datetime import datetime, timezone

    dataset_dir = Path(dataset_dir)
    out_path = out_path or (dataset_dir / RECEIPT_NAME)
    files: Dict[str, Dict[str, Any]] = {}
    for split, report in reports.items():
        for name, ident in report.file_identities.items():
            files[f"{split}/{name}"] = ident
    receipt = {
        "receipt_version": RECEIPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "dataset_dir": str(dataset_dir),
        "validated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "validator": "python.data.dataset_validation",
        "overall": overall,
        "definitive": all(r.is_definitive for r in reports.values()),
        "role": next(iter(reports.values())).role if reports else None,
        "files": files,
        "splits": {split: report.to_dict() for split, report in reports.items()},
    }
    if len(reports) == 1:
        receipt["split"] = next(iter(reports.keys()))
    elif dataset_dir.name in ("train", "val", "test"):
        receipt["split"] = dataset_dir.name
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
        f.write("\n")
    tmp.replace(out_path)
    return out_path


def read_receipt(dataset_dir: Path) -> Optional[Dict[str, Any]]:
    path = Path(dataset_dir) / RECEIPT_NAME
    if not path.is_file():
        # Split-level callers fall back to the dataset root receipt.
        p = Path(dataset_dir)
        if p.name in ("train", "val", "test") and (p.parent / RECEIPT_NAME).is_file():
            path = p.parent / RECEIPT_NAME
    if not path.is_file():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def verify_receipt(
    dataset_dir: Path,
    deep: bool = True,
    receipt: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, List[str], Optional[Dict[str, Any]]]:
    """Verify that the current bytes match the receipt's recorded identities.

    Args:
        deep: re-hash every file (cryptographic identity) instead of the cheap
            size+mtime_ns staleness check.
    Returns:
        (ok, failure_reasons, receipt_or_none)
    """
    dataset_dir = Path(dataset_dir)
    receipt = receipt or read_receipt(dataset_dir)
    if receipt is None:
        return False, [f"no validation receipt at {dataset_dir / RECEIPT_NAME}"], None
    reasons: List[str] = []
    if str(receipt.get("receipt_version", "")) != RECEIPT_VERSION:
        reasons.append(f"unknown receipt version {receipt.get('receipt_version')!r}")
    if receipt.get("schema_version") != CURRENT_SCHEMA_VERSION:
        reasons.append(
            f"schema version mismatch: receipt {receipt.get('schema_version')!r} != supported {CURRENT_SCHEMA_VERSION!r}"
        )
    if receipt.get("overall") != "pass":
        reasons.append(f"recorded validation overall={receipt.get('overall')!r}, not 'pass'")
    files: Dict[str, Dict[str, Any]] = receipt.get("files", {})
    # Resolve file paths against the candidate dataset root first (DI-13/P2-4):
    # a copied or promoted dataset must be verified against its CURRENT bytes,
    # never against a surviving original/staging directory.
    candidate_root = (
        dataset_dir.parent if dataset_dir.name in ("train", "val", "test") else dataset_dir
    )

    # Determine if this is an empty split (0 samples), where empty files lists are expected.
    is_empty_split = False
    meta_path = dataset_dir / "metadata.json"
    if meta_path.is_file():
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            if not isinstance(metadata, dict):
                raise ValueError("metadata.json root must be a JSON object")
            if int(metadata.get("num_samples", 0)) == 0:
                is_empty_split = True
        except Exception as exc:
            reasons.append(f"metadata.json unreadable or invalid: {exc}")

    # Always verify against the candidate dataset root. Falling back to the
    # receipt's recorded directory verified the ORIGINAL bytes and certified a
    # corrupted copy (ZC-033).
    base = candidate_root
    strip_prefix: Optional[str] = None
    if (
        dataset_dir.name not in ("train", "val", "test")
        and meta_path.is_file()
        and files
    ):
        first_rel = next(iter(sorted(files)))
        if (dataset_dir.parent / first_rel).exists():
            base = dataset_dir.parent
        elif first_rel.startswith(f"{dataset_dir.name}/"):
            strip_prefix = f"{dataset_dir.name}/"

    if not files and not is_empty_split:
        reasons.append("receipt records no file identities")
    for rel, ident in sorted(files.items()):
        resolved_rel = (
            rel[len(strip_prefix) :]
            if (strip_prefix is not None and rel.startswith(strip_prefix))
            else rel
        )
        path = base / resolved_rel
        if not path.is_file():
            reasons.append(f"{rel}: file missing")
            continue
        if deep:
            actual = sha256_file(path)
            expected = ident.get("sha256")
            if not expected or actual != expected:
                reasons.append(f"{rel}: sha256 {actual[:12]}… != receipt {str(expected)[:12]}…")
        else:
            if not identity_matches(path, ident):
                reasons.append(f"{rel}: size/mtime differ from receipt (stale receipt)")

    # Audit SA2-01: optional sidecar streams on disk (masks, relabeled targets)
    # must be cryptographically bound by the receipt. A receipt written before
    # those files existed or were hashed must not certify a dataset whose
    # loaders would consume unverified sidecars.
    split_dirs = (
        [(dataset_dir, dataset_dir.name)]
        if dataset_dir.name in ("train", "val", "test")
        else [(dataset_dir / split, split) for split in ("train", "val", "test")]
    )
    for split_path, split_name in split_dirs:
        for fname in (
            "masks.bin",
            "value_targets.bin",
            "policy_targets.bin",
            "dtz_targets.bin",
            "plies_left.bin",
        ):
            fpath = split_path / fname
            frel = f"{split_name}/{fname}"
            if fpath.is_file() and frel not in files:
                reasons.append(
                    f"{frel}: {fname} present on disk but not bound by this receipt "
                    f"(stale receipt predating {fname} binding); re-run "
                    "'zeropawn data validate --dir <dataset> --write-receipt'"
                )
    return (not reasons), reasons, receipt


# ────────────────────────────────────────────────────────────────────────────
# Consumption gate
# ────────────────────────────────────────────────────────────────────────────


@dataclass
class GateResult:
    data_dir: str
    role: Optional[DatasetRole]
    certified: bool
    receipt: Optional[Dict[str, Any]]
    masked_fraction: float
    num_samples: int
    warnings: List[str] = field(default_factory=list)


def require_validated_dataset(
    data_dir: Path | str,
    expected_role: Optional[str] = None,
    allow_uncertified: bool = False,
    deep: bool = True,
    consumer: str = "consumer",
) -> GateResult:
    """Fail-closed gate for any consumer about to read a dataset split.

    Enforces, before any batch is drawn:
    1. The split's role is known — either the consumer declares it via
       ``expected_role`` or the metadata declares it. Role is never inferred
       from directory names.
    2. The role-vs-labels invariant: a role requiring WDL labels fails when
       every outcome is masked. This invariant cannot be waived by
       ``allow_uncertified``; declare a policy-only role explicitly instead.
    3. A valid validation receipt binds the loaded bytes to a passing
       validation. Missing, stale, mismatched, or incomplete receipts fail
       unless ``allow_uncertified`` is set (which logs a loud, explicit
       UNCERTIFIED warning and returns ``certified=False``).

    Raises:
        DatasetContractError: when a required invariant is violated.
        FileNotFoundError: when metadata or outcomes.bin is missing.
    """
    from python.data.dataset_contract import classify_role as _classify

    data_dir = Path(data_dir)
    meta_path = data_dir / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Dataset metadata not found at {meta_path}")
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        if not isinstance(metadata, dict):
            raise ValueError("metadata.json root must be a JSON object")
        num_samples = int(metadata.get("num_samples", 0))
    except Exception as exc:
        raise DatasetContractError(
            f"{consumer}: invalid metadata.json at {meta_path}: {exc}"
        ) from exc

    role: Optional[DatasetRole]
    if expected_role:
        role = role_by_name(expected_role)
        if role is None:
            raise DatasetContractError(
                f"{consumer}: unknown expected role {expected_role!r}; "
                f"valid roles: games_wdl, policy_tactics, endgame_syzygy, unified"
            )
    else:
        role = _classify(metadata)

    outcomes_path = data_dir / "outcomes.bin"
    if not outcomes_path.is_file():
        raise FileNotFoundError(f"outcomes.bin missing in {data_dir}")
    outcomes = np.fromfile(outcomes_path, dtype=np.uint8)
    if outcomes.size not in (0, num_samples):
        raise DatasetContractError(
            f"{consumer}: outcomes.bin has {outcomes.size} rows but metadata declares "
            f"{num_samples} samples in {data_dir}"
        )
    n_masked = int((outcomes == OUTCOME_UNAVAILABLE).sum())
    masked_fraction = n_masked / max(1, outcomes.size)
    n_wdl = outcomes.size - n_masked

    if role is None:
        raise DatasetContractError(
            f"{consumer}: dataset at {data_dir} declares no recognizable role "
            f"(metadata kind={metadata.get('kind')!r}). Pass expected_role explicitly "
            "(games_wdl, policy_tactics, endgame_syzygy, unified) or fix the dataset metadata."
        )
    if role.requires_wdl_labels and outcomes.size > 0 and n_wdl == 0:
        raise DatasetContractError(
            f"{consumer}: dataset at {data_dir} plays role '{role.name}' which requires WDL "
            f"labels, but all {outcomes.size} outcomes are masked (255). It cannot be consumed "
            f"as {role.name} data. Rebuild the dataset with real outcome labels or explicitly "
            "declare a policy-only role if that is the intent."
        )

    warnings: List[str] = []
    ok, reasons, receipt = verify_receipt(data_dir, deep=deep)
    certified = False
    if ok:
        certified = True
    elif allow_uncertified:
        warnings.append(
            f"UNCERTIFIED DATA: {consumer} is consuming {data_dir} without a valid validation "
            f"receipt ({'; '.join(reasons[:4])}). This consumption is not covered by any "
            "validation contract."
        )
        logger.warning(warnings[-1])
    else:
        raise DatasetContractError(
            f"{consumer}: dataset at {data_dir} failed validation-receipt verification: "
            + "; ".join(reasons[:6])
            + ". Run 'zeropawn data validate --dir <dataset> --write-receipt' or pass "
            "allow_uncertified=True explicitly to bypass (not recommended for reported results)."
        )

    # Invariant (audit ZC-063): test splits must never be loaded into training pipelines.
    split_name = (
        (receipt.get("split") if receipt else None)
        or metadata.get("split")
        or (data_dir.name if data_dir.name in ("train", "val", "test") else None)
    )
    is_eval_consumer = (
        "eval" in consumer.lower() or "test" in consumer.lower()
    ) and "train" not in consumer.lower() and "replay" not in consumer.lower()
    if ((receipt and receipt.get("split") == "test") or split_name == "test") and not is_eval_consumer:
        raise DatasetContractError(
            f"{consumer}: cannot consume test split '{data_dir}' for training. "
            "Test splits are strictly reserved for evaluation."
        )

    # Enforce cross-split integrity (group-ID disjointness and state overlap)
    # when sibling split directories exist under the same dataset root.
    if data_dir.name in ("train", "val", "test"):
        sibling_splits = {
            name: data_dir.parent / name
            for name in ("train", "val", "test")
            if (data_dir.parent / name).is_dir()
            and (data_dir.parent / name / "metadata.json").is_file()
        }
        split_results: List[CheckResult] = []
        if "train" in sibling_splits and "val" in sibling_splits:
            split_results = check_split_integrity(
                sibling_splits["train"],
                sibling_splits["val"],
                exhaustive_states=deep,
                test_dir=sibling_splits.get("test"),
            )
        elif "train" in sibling_splits and "test" in sibling_splits:
            split_results = check_split_integrity(
                sibling_splits["train"],
                sibling_splits["test"],
                exhaustive_states=deep,
            )
        elif "val" in sibling_splits and "test" in sibling_splits:
            split_results = check_split_integrity(
                sibling_splits["val"],
                sibling_splits["test"],
                exhaustive_states=deep,
            )
        failed_splits = [r for r in split_results if r.status == CheckStatus.FAIL]
        if failed_splits:
            msg = (
                f"{consumer}: split integrity check failed under {data_dir.parent}: "
                + "; ".join(r.detail for r in failed_splits)
            )
            if allow_uncertified:
                warnings.append(f"UNCERTIFIED DATA: {msg}")
                logger.warning(warnings[-1])
            else:
                raise DatasetContractError(msg)

    return GateResult(
        data_dir=str(data_dir),
        role=role,
        certified=certified,
        receipt=receipt if certified else None,
        masked_fraction=masked_fraction,
        num_samples=num_samples,
        warnings=warnings,
    )
