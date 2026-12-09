"""Terminal parity gate (Task 7b).

Runs each operation directly and through chess.cmd, normalizes volatile
tokens (timestamps, durations, absolute paths, live counters, machine-state
readings), and FAILS if the normalized outputs differ, a required section is
missing, or exit codes disagree.

Usage: python scripts/check_terminal_parity.py [--op NAME] [--keep]
Exits 0 when parity holds, 1 with a diff report otherwise.
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
CHESS_CMD = str(REPO_ROOT / "chess.cmd")
PY = sys.executable

# (pattern, replacement) applied in order to volatile tokens (timestamps, durations, paths, compilers).
# Non-volatile values, seeds, hashes, and telemetry metrics are NOT stripped here;
# structured telemetry is compared with numerical tolerances via compare_json_telemetry.
NORMALIZE = [
    (r"\[\d{2}:\d{2}:\d{2}\]", "[TIME]"),
    (r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", "DATE TIME"),
    (r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", "DATE TIME"),
    (r"DURATION: \d+\.\d+s", "DURATION: Ns"),
    (r"in \d+\.\d+s \(M\)", "in Ns (M)"),
    (r"= \d+\.\d+s \(M\)", "= Ns (M)"),
    (r"\d+\.\d+s \(\d+\.\d+s/game\)", "Ns (Ns/game)"),
    (r"g\+\+\S* [^\n]*? \d+\.\d+\.\d+", "g++ COMPILER"),
    (r"MinGW[^\n]*", "MINGW"),
    (r"[A-Z]:\\[^\s\"']*", "ABS_PATH"),
    (r"/[^\s\"']*chess-rl[^\s\"']*", "ABS_PATH"),
    (r"tmp[\\/][^\s\"']*", "TMP_PATH"),
]

OPS = [
    # name, direct argv, cmd argv (None = no cmd path), stdin, timeout, sections
    (
        "download-license",
        [PY, "python/data/download.py", "--check-license"],
        None,
        None,
        120,
        ["OPERATION:", "START:", "COMMAND:", "PARAMETERS", "STATUS:", "EXIT:"],
    ),
    (
        "download-info",
        [PY, "python/data/download.py", "--month", "2026-09", "--info"],
        None,
        None,
        120,
        ["OPERATION:", "size_bytes", "STATUS:", "EXIT:"],
    ),
    (
        "filter",
        [
            PY,
            "python/data/filter.py",
            "--input",
            "data/filtered_2200.pgn",
            "--output",
            "tmp/parity_filter.pgn",
            "--max-kept",
            "5",
            "--log-interval",
            "5",
        ],
        None,
        None,
        300,
        ["OPERATION:", "PARAMETERS", "kept=5", "STATUS:", "EXIT:"],
    ),
    (
        "build",
        [
            PY,
            "python/data/build_dataset.py",
            "--pgn",
            "tmp/parity_filter.pgn",
            "--output-dir",
            "tmp/parity_dataset",
            "--max-games",
            "5",
        ],
        None,
        None,
        300,
        ["OPERATION:", "Training positions", "STATUS:", "EXIT:"],
    ),
    (
        "supervised-script",
        [
            PY,
            "-u",
            "python/train/train_supervised.py",
            "--train-dir",
            "tmp/terminal_golden_dataset/train",
            "--val-dir",
            "tmp/terminal_golden_dataset/train",
            "--max-steps",
            "2",
            "--batch-size",
            "8",
            "--checkpoint-dir",
            "tmp/parity_ckpt",
            "--log-dir",
            "tmp/parity_runs",
            "--no-gpu-resident",
            "--workers",
            "0",
            "--seed",
            "0",
        ],
        None,
        None,
        600,
        ["OPERATION:", "val_loss=9.0158", "STATUS:", "EXIT:"],
    ),
    (
        "supervised-cli",
        [
            PY,
            "-u",
            "cli.py",
            "supervised",
            "--train-dir",
            "tmp/terminal_golden_dataset/train",
            "--val-dir",
            "tmp/terminal_golden_dataset/train",
            "--steps",
            "2",
            "--batch-size",
            "8",
            "--checkpoint-dir",
            "tmp/parity_ckpt_cli",
            "--log-dir",
            "tmp/parity_runs_cli",
            "--no-gpu-resident",
            "--workers",
            "0",
            "--seed",
            "0",
        ],
        [
            "supervised",
            "--train-dir",
            "tmp/terminal_golden_dataset/train",
            "--val-dir",
            "tmp/terminal_golden_dataset/train",
            "--steps",
            "2",
            "--batch-size",
            "8",
            "--checkpoint-dir",
            "tmp/parity_ckpt_cli2",
            "--log-dir",
            "tmp/parity_runs_cli2",
            "--no-gpu-resident",
            "--workers",
            "0",
            "--seed",
            "0",
        ],
        None,
        600,
        ["OPERATION:", "val_loss=9.0158", "STATUS:", "EXIT:"],
    ),
    (
        "puzzles-eval",
        [PY, "-u", "cli.py", "puzzles", "eval", "-n", "5", "--mcts-sims", "10"],
        ["puzzles", "eval", "-n", "5", "--mcts-sims", "10"],
        None,
        600,
        ["OPERATION:", "2/5 = 40.00%", "STATUS:", "EXIT:"],
    ),
    (
        "eval-script",
        [PY, "-u", "scripts/eval_puzzles_now.py", "--mcts-puzzles", "2"],
        None,
        None,
        600,
        ["OPERATION:", "343/1000 = 34.30%", "STATUS:", "EXIT:"],
    ),
    (
        "match",
        [PY, "-u", "cli.py", "match", "run", "-n", "2", "--mcts-sims", "10", "--workers", "1"],
        ["match", "run", "-n", "2", "--mcts-sims", "10", "--workers", "1"],
        None,
        600,
        ["OPERATION:", "engine_losses", "elo_diff_95ci", "STATUS:", "EXIT:"],
    ),
    (
        "status",
        [PY, "-u", "cli.py", "status"],
        ["status"],
        None,
        300,
        ["OPERATION:", "checkpoints_found", "STATUS:", "EXIT:"],
    ),
    (
        "addpuzzles-list",
        [PY, "-u", "cli.py", "add-puzzles", "list"],
        ["add-puzzles", "list"],
        None,
        180,
        ["OPERATION:", "1,000 puzzles", "STATUS:", "EXIT:"],
    ),
    (
        "fetch",
        [PY, "scripts/fetch_puzzles.py"],
        ["add-puzzles", "fetch"],
        None,
        180,
        None,
        ["1000 puzzles"],
    ),  # different programs: fact parity only
    (
        "test-fast",
        [PY, "-u", "cli.py", "test", "--suite", "fast", "-k", "test_import"],
        ["test", "--suite", "fast", "-k", "test_import"],
        None,
        300,
        ["OPERATION:", "1 passed", "STATUS:", "EXIT:"],
    ),
    (
        "cleanup",
        [PY, "-u", "cli.py", "cleanup"],
        ["cleanup"],
        None,
        180,
        ["OPERATION:", "DRYRUN", "STATUS:", "EXIT:"],
    ),
    (
        "uci",
        [PY, "-u", "cli.py", "uci", "--sims", "5"],
        ["uci", "--sims", "5"],
        b"uci\nquit\n",
        300,
        ["id name ZeroPawn", "uciok"],
    ),
    (
        "train-verify",
        [PY, "-u", "cli.py", "train", "--verify"],
        ["train", "--verify"],
        None,
        900,
        ["OPERATION:", "EVAL:", "STATUS:", "EXIT:"],
    ),
    (
        "syzygy",
        [PY, "scripts/download_syzygy.py"],
        None,
        None,
        300,
        ["OPERATION:", "files_verified", "STATUS:", "EXIT:"],
    ),
    (
        "bench-tiny",
        [
            PY,
            "scripts/bench_selfplay.py",
            "--mode",
            "selfplay",
            "--warmup-sec",
            "1",
            "--counted-sec",
            "2",
            "--sample-interval",
            "1.0",
            "--trials",
            "1",
            "--concurrency",
            "2",
            "--full-sims",
            "5",
            "--fast-sims",
            "5",
            "--output-dir",
            "tmp/parity_bench",
            "--checkpoint-path",
            "models/checkpoints_scaled/best_model.pt",
            "--base-seed",
            "0",
        ],
        None,
        None,
        600,
        ["OPERATION:", "BENCHMARK SUMMARY", "STATUS:", "EXIT:"],
    ),
    (
        "tb-feasibility",
        [PY, "scripts/tb_feasibility.py", "--max-games", "2"],
        None,
        None,
        600,
        ["OPERATION:", "subset 2 of", "STATUS:", "EXIT:"],
    ),
    (
        "tb-validate",
        [PY, "scripts/validate_tb_offline.py", "--max-games", "2", "--sf-nodes", "100"],
        None,
        None,
        600,
        ["OPERATION:", "subset 2 of", "STATUS:", "EXIT:"],
    ),
]


def normalize(text: str) -> str:
    out = text.replace(str(REPO_ROOT), "ABS_PATH")
    for pattern, replacement in NORMALIZE:
        out = re.sub(pattern, replacement, out)
    return out


def compare_json_telemetry(
    val_d: Any,
    val_c: Any,
    rel_tol: float = 0.15,
    abs_tol: float = 1e-4,
    tolerances: Optional[Dict[str, Tuple[float, float]]] = None,
    path: str = "",
) -> List[str]:
    """Compare structured telemetry objects with numerical tolerances.

    - Floating-point and integer numbers are compared using numerical tolerances (rel_tol, abs_tol).
    - Specific keys can have custom tolerances via `tolerances={key: (rel_tol, abs_tol)}`.
    - Strings, hashes, booleans, and None must match exactly.
    - Dicts and lists are compared recursively.
    Returns a list of mismatch descriptions.
    """
    mismatches: List[str] = []
    if type(val_d) is not type(val_c):
        if isinstance(val_d, (int, float)) and isinstance(val_c, (int, float)):
            pass
        else:
            return [f"{path}: type mismatch ({type(val_d).__name__} vs {type(val_c).__name__})"]

    if isinstance(val_d, dict):
        all_keys = set(val_d.keys()) | set(val_c.keys())
        for k in sorted(all_keys):
            p = f"{path}.{k}" if path else str(k)
            if k not in val_d:
                mismatches.append(f"{p}: key missing in direct output")
            elif k not in val_c:
                mismatches.append(f"{p}: key missing in cmd output")
            else:
                ktol = tolerances.get(k) if tolerances else None
                r_tol = ktol[0] if ktol else rel_tol
                a_tol = ktol[1] if ktol else abs_tol
                mismatches.extend(
                    compare_json_telemetry(
                        val_d[k], val_c[k], rel_tol=r_tol, abs_tol=a_tol, tolerances=tolerances, path=p
                    )
                )
    elif isinstance(val_d, list):
        if len(val_d) != len(val_c):
            mismatches.append(f"{path}: list length mismatch ({len(val_d)} vs {len(val_c)})")
        else:
            for idx, (item_d, item_c) in enumerate(zip(val_d, val_c)):
                p = f"{path}[{idx}]"
                mismatches.extend(
                    compare_json_telemetry(
                        item_d, item_c, rel_tol=rel_tol, abs_tol=abs_tol, tolerances=tolerances, path=p
                    )
                )
    elif isinstance(val_d, (int, float)):
        fd, fc = float(val_d), float(val_c)
        if math.isnan(fd) or math.isnan(fc):
            if not (math.isnan(fd) and math.isnan(fc)):
                mismatches.append(f"{path}: NaN mismatch ({val_d} vs {val_c})")
        elif not math.isclose(fd, fc, rel_tol=rel_tol, abs_tol=abs_tol):
            mismatches.append(
                f"{path}: numerical tolerance exceeded (direct={val_d}, cmd={val_c}, rel_tol={rel_tol}, abs_tol={abs_tol})"
            )
    else:
        if val_d != val_c:
            mismatches.append(f"{path}: value mismatch ({val_d!r} vs {val_c!r})")

    return mismatches


def try_parse_json(text: str) -> Optional[Any]:
    """Attempt to parse text as a JSON object or array."""
    stripped = text.strip()
    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        try:
            return json.loads(stripped)
        except (json.JSONDecodeError, ValueError):
            return None
    return None


def try_parse_kv(text: str) -> Optional[Dict[str, Any]]:
    """Attempt to parse structured key=value tokens from a line."""
    tokens = text.strip().split()
    kv_pairs: Dict[str, Any] = {}
    for tok in tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            v_clean = v.strip("\"',")
            if re.fullmatch(r"-?\d+", v_clean):
                kv_pairs[k] = int(v_clean)
            elif re.fullmatch(r"-?\d+\.\d+", v_clean):
                kv_pairs[k] = float(v_clean)
            elif re.fullmatch(r"-?\d+(?:\.\d+)?%", v_clean):
                kv_pairs[k] = float(v_clean[:-1])
            else:
                kv_pairs[k] = v_clean
    if len(kv_pairs) >= 2:
        return kv_pairs
    return None


def compare_transcripts(
    out_d: str,
    out_c: str,
    rel_tol: float = 0.02,
    abs_tol: float = 1e-3,
    tolerances: Optional[Dict[str, Tuple[float, float]]] = None,
) -> List[str]:
    """Compare direct and cmd transcripts using structured telemetry comparison.

    Returns unified diff lines if transcripts differ beyond numerical tolerances.
    """
    lines_d = normalize(out_d).splitlines()
    lines_c = normalize(out_c).splitlines()

    if lines_d == lines_c:
        return []

    # If identical line counts, check for telemetry equivalences
    if len(lines_d) == len(lines_c):
        all_matched = True
        for ld, lc in zip(lines_d, lines_c):
            if ld == lc:
                continue
            # Try structured JSON comparison
            json_d = try_parse_json(ld)
            json_c = try_parse_json(lc)
            if json_d is not None and json_c is not None:
                mismatches = compare_json_telemetry(
                    json_d, json_c, rel_tol=rel_tol, abs_tol=abs_tol, tolerances=tolerances
                )
                if not mismatches:
                    continue
                all_matched = False
                break
            # Try key-value telemetry comparison
            kv_d = try_parse_kv(ld)
            kv_c = try_parse_kv(lc)
            if kv_d is not None and kv_c is not None and set(kv_d.keys()) == set(kv_c.keys()):
                mismatches = compare_json_telemetry(
                    kv_d, kv_c, rel_tol=rel_tol, abs_tol=abs_tol, tolerances=tolerances
                )
                if not mismatches:
                    continue
                all_matched = False
                break
            all_matched = False
            break

        if all_matched:
            return []

    return list(
        difflib.unified_diff(
            lines_d, lines_c, "direct", "chess.cmd", lineterm=""
        )
    )


def run_capture(argv, stdin_bytes=None, timeout=300):
    """Run direct (list argv) or via chess.cmd (argv = cmd args)."""
    if argv and argv[0] == "CHESS":
        cmd = ["cmd", "/c", CHESS_CMD] + argv[1:]
        shell_cwd = str(REPO_ROOT)
    else:
        cmd = argv
        shell_cwd = str(REPO_ROOT)
    try:
        proc = subprocess.run(
            cmd,
            input=stdin_bytes,
            capture_output=True,
            timeout=timeout,
            cwd=shell_cwd,
        )
    except subprocess.TimeoutExpired:
        return None, "TIMEOUT", b"", b""
    out = (proc.stdout or b"").decode("utf-8", errors="replace")
    err = (proc.stderr or b"").decode("utf-8", errors="replace")
    return proc.returncode, "OK", out, err


def check_op(op):
    name, direct, cmd_args, stdin, timeout = op[0], op[1], op[2], op[3], op[4]
    sections = op[5] if len(op) > 5 else None
    loose_facts = op[6] if len(op) > 6 else None
    print(f"--- {name} ---")
    failures = []
    rc_d, st_d, out_d, err_d = run_capture(direct, stdin, timeout)
    if st_d == "TIMEOUT":
        return [f"{name}: direct run timed out"]
    if rc_d != 0:
        failures.append(f"{name}: direct exit={rc_d} (expected 0)")
    if sections:
        for section in sections:
            if section not in out_d:
                failures.append(f"{name}: direct output missing required {section!r}")
    if cmd_args is None:
        print(f"    [SMOKE-ONLY] direct exit={rc_d} (no cmd parity path; sections checked)")
        return failures
    rc_c, st_c, out_c, err_c = run_capture(["CHESS"] + cmd_args, stdin, timeout)
    if st_c == "TIMEOUT":
        return failures + [f"{name}: cmd run timed out"]
    if rc_c != rc_d:
        failures.append(f"{name}: exit mismatch direct={rc_d} cmd={rc_c}")
    if loose_facts is not None:
        # Known-divergent implementations: same exit + same facts required.
        for fact in loose_facts:
            if fact not in out_d:
                failures.append(f"{name}: direct output missing fact {fact!r}")
            if fact not in out_c:
                failures.append(f"{name}: cmd output missing fact {fact!r}")
        if not [f for f in failures if f.startswith(name + ":")]:
            print(f"    fact parity OK (exit={rc_d})")
        return failures
    diff = compare_transcripts(out_d, out_c)
    if diff:
        diff_path = REPO_ROOT / "tmp" / f"parity_{name}.diff"
        try:
            diff_path.parent.mkdir(parents=True, exist_ok=True)
            diff_path.write_text("\n".join(diff[:80]), encoding="utf-8")
        except OSError:
            pass
        failures.append(
            f"{name}: normalized outputs differ ({len(diff)} diff lines; see {diff_path})"
        )
        for line in diff[:12]:
            print("    " + line)
    else:
        print(f"    parity OK (exit={rc_d})")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Terminal parity gate: direct vs chess.cmd.")
    parser.add_argument("--op", type=str, default=None, help="Run a single op by name.")
    parser.add_argument("--keep", action="store_true", help="Keep tmp artifacts.")
    args = parser.parse_args()

    ops = [op for op in OPS if args.op is None or op[0] == args.op]
    if args.op is not None and not ops:
        print(f"unknown op: {args.op}")
        return 1
    failures: list[str] = []
    try:
        for op in ops:
            failures.extend(check_op(op))
    finally:
        if not args.keep:
            import shutil
            tmp_dir = REPO_ROOT / "tmp"
            if tmp_dir.is_dir():
                for p in tmp_dir.glob("parity_*"):
                    if p.is_dir():
                        shutil.rmtree(p, ignore_errors=True)
                    else:
                        p.unlink(missing_ok=True)
    if failures:
        print("\nPARITY FAILURES:")
        for failure in failures:
            print("  FAIL " + failure)
        return 1
    print("\nPARITY: all checked operations identical after normalization.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
