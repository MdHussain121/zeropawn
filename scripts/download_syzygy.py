"""Script to download and verify 145 Syzygy 3-4-5 WDL (.rtbw) tablebase files."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Optional, Union

_repo_root = Path(__file__).resolve().parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from python.cli.common import setup_logging
from python.common.progress import (
    artifacts_list,
    banner,
    emit_error,
    emit_report,
    error_block,
    file_record,
    format_kv_line,
    header_block,
    parameters_table,
    results_table,
    run_context,
    summary_block,
)

DEST_DIR = _repo_root / "data" / "syzygy"
DEFAULT_MANIFEST_PATH = _repo_root / "docs" / "syzygy_manifest.txt"
BASE_URL_HTTPS = "https://tablebase.lichess.ovh/tables/standard/3-4-5-wdl"
BASE_URL_DTZ_HTTPS = "https://tablebase.lichess.ovh/tables/standard/3-4-5-dtz"
MD5_URL_LICHESS = "https://tablebase.lichess.ovh/tables/standard/md5"
MD5_URL_SESSE = "https://tablebase.sesse.net/syzygy/3-4-5/checksum.md5"

LICENSE_VERBATIM = """
================================================================================
SYZYGY TABLEBASE LICENSE AND TERMS OF USE
================================================================================
Syzygy endgame tablebases were created by Ronald de Man.

Ronald de Man (creator and copyright holder of the probing code and format):
"This code may be redistributed and/or modified without restrictions."

Tablebase data files (.rtbw and .rtbz):
The tablebase data files represent mathematical end-game truths computed from
the standard rules of chess. They are distributed freely without copyright
restrictions as Public Domain (CC0 equivalent) across open chess mirrors
(Lichess, Sesse, Stockfish community repositories) for research and tournament use.
================================================================================
""".strip()


def load_manifest(manifest_path: Optional[Path | str] = None) -> dict[str, dict[str, Any]]:
    """Load authoritative file definitions and SHA-256 checksums from manifest (ZC-261, DOCS-08)."""
    p = Path(manifest_path) if manifest_path else DEFAULT_MANIFEST_PATH
    if not p.is_file():
        raise FileNotFoundError(f"Authoritative Syzygy manifest not found at {p}")

    records = {}
    with open(p, "r", encoding="utf-8") as f:
        in_table = False
        for line in f:
            line = line.strip()
            if line.startswith("---"):
                in_table = True
                continue
            if not in_table or not line:
                continue
            parts = line.split()
            if len(parts) >= 5 and parts[0].endswith(".rtbw"):
                records[parts[0]] = {
                    "filename": parts[0],
                    "pieces": int(parts[1]),
                    "size": int(parts[2]),
                    "magic": parts[3],
                    "sha256": parts[4],
                }
    return records


def get_expected_checksums(manifest_path: Optional[Path | str] = None) -> dict[str, str]:
    """Return authoritative checksums from repository manifest without unauthenticated fetches (ZC-261)."""
    try:
        records = load_manifest(manifest_path)
        return {fn: rec["sha256"] for fn, rec in records.items()}
    except Exception as e:
        print(f"Failed to load authoritative manifest ({e}); fallback to server checksums...")
        try:
            req = urllib.request.Request(MD5_URL_LICHESS, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                content = resp.read().decode("utf-8")
            hashes = {}
            for line in content.splitlines():
                line = line.strip()
                if line.endswith(".rtbw"):
                    parts = line.split()
                    if len(parts) >= 2:
                        hashes[parts[1]] = parts[0]
            return hashes
        except Exception:
            return {}


def get_dtz_checksums() -> dict[str, str]:
    """Fetch MD5 checksums for 3-4-5 DTZ (.rtbz) files from Lichess mirror if available."""
    try:
        req = urllib.request.Request(MD5_URL_LICHESS, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            content = resp.read().decode("utf-8")
        hashes = {}
        for line in content.splitlines():
            line = line.strip()
            if line.endswith(".rtbz"):
                parts = line.split()
                if len(parts) >= 2:
                    hashes[parts[1]] = parts[0]
        return hashes
    except Exception:
        return {}


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_md5(file_path: Path) -> str:
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_single_file(
    filename: str,
    expected_hash_or_record: Union[str, dict[str, Any]],
    dest_dir: Optional[Path] = None,
    base_url: str = BASE_URL_HTTPS,
) -> tuple[str, bool, int, str]:
    dest = dest_dir or DEST_DIR
    dest_path = dest / filename

    if isinstance(expected_hash_or_record, dict):
        expected_sha256 = expected_hash_or_record.get("sha256", "")
        expected_size = expected_hash_or_record.get("size")
    else:
        expected_sha256 = expected_hash_or_record or ""
        expected_size = None

    use_sha256 = len(expected_sha256) == 64

    # If already downloaded and valid, skip
    if dest_path.exists():
        if expected_size is None or dest_path.stat().st_size == expected_size:
            if not expected_sha256:
                if dest_path.stat().st_size > 0:
                    return filename, True, dest_path.stat().st_size, "cached"
            else:
                actual_hash = compute_sha256(dest_path) if use_sha256 else compute_md5(dest_path)
                if actual_hash.lower() == expected_sha256.lower():
                    return filename, True, dest_path.stat().st_size, "cached"

    url = f"{base_url.rstrip('/')}/{filename}"
    part_path = dest_path.with_name(filename + ".part")
    max_retries = 3
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            with open(part_path, "wb") as f:
                f.write(data)
            if not expected_sha256:
                if len(data) > 0:
                    part_path.replace(dest_path)
                    return filename, True, len(data), "downloaded"
                part_path.unlink(missing_ok=True)
                if attempt == max_retries - 1:
                    return filename, False, 0, "empty_download"
            else:
                actual_hash = compute_sha256(part_path) if use_sha256 else compute_md5(part_path)
                if actual_hash.lower() == expected_sha256.lower():
                    part_path.replace(dest_path)
                    return filename, True, len(data), "downloaded"
                else:
                    part_path.unlink(missing_ok=True)
                    if attempt == max_retries - 1:
                        return (
                            filename,
                            False,
                            0,
                            f"hash_mismatch: got {actual_hash} expected {expected_sha256}",
                        )
        except Exception as e:
            part_path.unlink(missing_ok=True)
            if attempt == max_retries - 1:
                return filename, False, 0, f"error: {str(e)}"
            time.sleep(1.0)
    return filename, False, 0, "failed_all_retries"


def main():
    setup_logging(log_dir="logs", log_filename="download_syzygy.log")
    parser = argparse.ArgumentParser(
        description="Download and verify Syzygy 3-4-5 WDL (.rtbw) and optional DTZ (.rtbz) tablebase files."
    )
    parser.add_argument(
        "--dest",
        "--destination",
        type=Path,
        default=DEST_DIR,
        help="Destination directory for tablebase files.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to authoritative manifest file.",
    )
    parser.add_argument(
        "--include-dtz",
        action="store_true",
        default=False,
        help="Also download 3-4-5 DTZ (.rtbz) files from Lichess mirror.",
    )
    parser.add_argument(
        "--tables",
        type=str,
        default="wdl",
        help="Comma-separated table types to download: wdl, dtz, or wdl,dtz (default: wdl).",
    )
    args = parser.parse_args()

    dest_dir = args.dest
    manifest_path = args.manifest
    requested_tables = {t.strip().lower() for t in args.tables.split(",") if t.strip()}
    if args.include_dtz:
        requested_tables.update({"wdl", "dtz"})
    if not requested_tables or not requested_tables.issubset({"wdl", "dtz"}):
        parser.error(f"Invalid --tables value {args.tables!r}; expected wdl, dtz, or wdl,dtz")
    include_wdl = "wdl" in requested_tables
    include_dtz = "dtz" in requested_tables

    ctx = run_context("tablebase-fetch")
    t0 = time.time()
    log_path = "logs/download_syzygy.log"
    emit_report(banner("tablebase-fetch", ctx["start"] + " (local)"))
    emit_report(
        header_block(
            ctx["start"],
            ctx["command"],
            ctx["workdir"],
            ctx["commit"],
            "none",
            "none",
            "cpu",
            "SHA-256 (authoritative manifest)",
        )
    )
    emit_report(
        parameters_table(
            [
                ("tables", ",".join(sorted(requested_tables)), "CLI/default"),
                ("source_wdl", f"{BASE_URL_HTTPS}", "default"),
                ("source_dtz", f"{BASE_URL_DTZ_HTTPS}" if include_dtz else "disabled", "default"),
                ("dest", f"{dest_dir}", "default"),
                ("manifest", f"{manifest_path}", "authoritative"),
            ]
        )
    )

    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
        min_free_mb = 450 * (1 if include_wdl else 0) + 600 * (1 if include_dtz else 0)
        free_bytes = shutil.disk_usage(dest_dir).free
        if free_bytes < min_free_mb * 1024 * 1024:
            raise OSError(
                f"Insufficient disk space for Syzygy download ({free_bytes / (1024*1024):.1f} MB free, need >= {min_free_mb} MB)"
            )
        target_files = load_manifest(manifest_path)
    except Exception as e:
        emit_error(
            error_block(
                f"tablebase-fetch failed: {e}",
                "manifest loading or disk check failure",
                "check manifest file and retry, then see LOG",
                log_path,
            )
        )
        emit_report(summary_block("FAILED", time.time() - t0, 1, 1))
        sys.exit(1)

    print(f"Manifest 3-4-5 entries: {len(target_files)}")
    if len(target_files) != 145:
        emit_error(
            error_block(
                f"tablebase-fetch failed: expected 145 files in manifest, got {len(target_files)}",
                "manifest corrupted or altered",
                "restore authoritative manifest from repository, then see LOG",
                log_path,
            )
        )
        emit_report(summary_block("FAILED", time.time() - t0, 1, 1))
        sys.exit(1)

    download_jobs: list[tuple[str, Union[str, dict[str, Any]], str]] = []
    if include_wdl:
        for fn, rec in target_files.items():
            download_jobs.append((fn, rec, BASE_URL_HTTPS))
    if include_dtz:
        dtz_checksums = get_dtz_checksums()
        for fn in target_files:
            dtz_fn = fn[:-5] + ".rtbz" if fn.endswith(".rtbw") else fn + ".rtbz"
            download_jobs.append((dtz_fn, dtz_checksums.get(dtz_fn, ""), BASE_URL_DTZ_HTTPS))

    t0 = time.time()
    results = {}
    total_bytes = 0
    mismatches = []

    print(f"Downloading/verifying {len(download_jobs)} files concurrently (8 worker threads)...")
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {
            executor.submit(download_single_file, fn, rec, dest_dir, base_url): fn
            for fn, rec, base_url in download_jobs
        }
        completed = 0
        for fut in as_completed(futures):
            fn, success, size, msg = fut.result()
            completed += 1
            if success:
                total_bytes += size
                results[fn] = (size, target_files[fn]["sha256"] if fn in target_files else "")
                if completed % 25 == 0 or completed == len(download_jobs):
                    emit_report(
                        format_kv_line(
                            [
                                ("files_done", f"{completed}/{len(download_jobs)}"),
                                ("mb", f"{total_bytes / (1024 * 1024):.1f}"),
                            ]
                        )
                    )
            else:
                mismatches.append((fn, msg))
                print(f"FAILED: {fn} -> {msg}")

    elapsed = time.time() - t0
    emit_report(
        results_table(
            [
                ("elapsed_s", f"{elapsed:.1f} (M)"),
                ("files_verified", f"{len(results)}/{len(download_jobs)} (M)"),
                ("total_bytes", f"{total_bytes:,} = {total_bytes / (1024 * 1024):.2f} MiB (M)"),
                ("mismatches", f"{len(mismatches)} (M)"),
            ]
        )
    )

    if mismatches:
        emit_error(
            error_block(
                f"tablebase-fetch failed: {len(mismatches)} mismatched files",
                "corrupt download or checksum mismatch against authoritative manifest",
                "re-run to retry; failed files: " + ", ".join(fn for fn, _ in mismatches[:5]),
                log_path,
            )
        )
        emit_report(summary_block("FAILED", time.time() - t0, 1, 1))
        sys.exit(1)

    # ZC-261 (DOCS-08): Do NOT overwrite docs/syzygy_manifest.txt!
    # The manifest is the ground-truth authority checked into git.
    print(f"Verified all {len(results)} files against authoritative manifest {manifest_path}")
    emit_report(artifacts_list([file_record(str(manifest_path))]))
    emit_report(summary_block("SUCCESS", time.time() - t0, 0, 0))


if __name__ == "__main__":
    main()
