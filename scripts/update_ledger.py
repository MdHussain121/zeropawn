import os
import json

PROJECT_ROOT = r"c:\Users\moham\Music\chess\chess-rl"
ledger_path = os.path.join(PROJECT_ROOT, "audit-fixes", "ledger.json")
ledger_md_path = os.path.join(PROJECT_ROOT, "audit-fixes", "LEDGER.md")

with open(ledger_path, "r", encoding="utf-8") as f:
    ledger = json.load(f)

# WP-C3 updates
ledger["ZC-014"]["status"] = "false_positive"
ledger["ZC-014"]["fix_summary"] = "TablebaseAdjudicator does not probe child moves or assign policy; worker falls back to MCTS"
ledger["ZC-014"]["verification_result"] = "Pending Independent Verifier"
ledger["ZC-014"]["notes"] = "WP-C3 report at audit-fixes/reports/WP-C3.md"

ledger["ZC-018"]["status"] = "false_positive"
ledger["ZC-018"]["fix_summary"] = "Replay buffer does not ingest PGN or write masks; build_dataset.py generates exact legal masks"
ledger["ZC-018"]["verification_result"] = "Pending Independent Verifier"
ledger["ZC-018"]["notes"] = "WP-C3 report at audit-fixes/reports/WP-C3.md"

ledger["ZC-019"]["status"] = "fixed"
ledger["ZC-019"]["fix_summary"] = "Synchronized current stream with sync_event before reading state_dict, chained copy_done_event to serving stream"
ledger["ZC-019"]["verification_result"] = "Local tests pass (test_cuda_streams, test_inference_server_reload_safety)"
ledger["ZC-019"]["notes"] = "Fixed in python/selfplay/inference_server.py"

# WP-C4 updates
ledger["ZC-002"]["status"] = "needs_human"
ledger["ZC-002"]["fix_summary"] = "Locus misattribution: connect4_net.py is neural net; constant 1.0f turn plane is in cpp/src/connect4.cpp:157"
ledger["ZC-002"]["verification_result"] = "Pending decision / C++ update"
ledger["ZC-002"]["notes"] = "Locus in cpp/src/connect4.cpp:157 outside WP-C4. Documented contract in connect4_net.py"

ledger["ZC-016"]["status"] = "fixed"
ledger["ZC-016"]["fix_summary"] = "Masked synthetic neutral priors [0.3, 0.4, 0.3] at ply >= 10 in train_opening_step"
ledger["ZC-016"]["verification_result"] = "Local tests pass (test_data_integrity_p2_fixes, test_opening_policy_training)"
ledger["ZC-016"]["notes"] = "Fixed in python/train/train_opening_policy.py"

ledger["ZC-017"]["status"] = "fixed"
ledger["ZC-017"]["fix_summary"] = "Integrated legal_masked_policy_loss into train_opening_policy with batch legal mask"
ledger["ZC-017"]["verification_result"] = "Local tests pass (test_opening_policy_training)"
ledger["ZC-017"]["notes"] = "Fixed in python/train/train_opening_policy.py"

ledger["ZC-020"]["status"] = "fixed"
ledger["ZC-020"]["fix_summary"] = "Supported explicit legal_mask in train_rl for policy entropy bonus calculation"
ledger["ZC-020"]["verification_result"] = "Local tests pass (test_train_rl, test_supervised_policy)"
ledger["ZC-020"]["notes"] = "Fixed in python/train/train_rl.py"

ledger["ZC-023"]["status"] = "fixed"
ledger["ZC-023"]["fix_summary"] = "Verified legal_masked_policy_loss restricts label smoothing mass strictly to legal moves"
ledger["ZC-023"]["verification_result"] = "Local tests pass (9/9 in test_legal_mask_loss)"
ledger["ZC-023"]["notes"] = "Verified in python/train/train_supervised.py"

ledger["ZC-025"]["status"] = "fixed"
ledger["ZC-025"]["fix_summary"] = "Updated run_metadata to final_status before calling save_checkpoint(latest_checkpoint.pt)"
ledger["ZC-025"]["verification_result"] = "Local tests pass (test_train_supervised)"
ledger["ZC-025"]["notes"] = "Fixed in python/train/train_supervised.py"

ledger["ZC-026"]["status"] = "fixed"
ledger["ZC-026"]["fix_summary"] = "Enforced benchmark quarantine against eval_puzzles.csv and certified_benchmark.csv in learn_from_mistakes"
ledger["ZC-026"]["verification_result"] = "Local tests pass"
ledger["ZC-026"]["notes"] = "Fixed in python/train/learn_from_mistakes.py"

ledger["ZC-027"]["status"] = "fixed"
ledger["ZC-027"]["fix_summary"] = "Added zero-valid-target guard returning 0.0 with grad instead of tensor(nan) when targets are all -100"
ledger["ZC-027"]["verification_result"] = "Local tests pass"
ledger["ZC-027"]["notes"] = "Fixed in python/train/learn_from_mistakes.py"

# WP-C6 updates
ledger["ZC-021"]["status"] = "fixed"
ledger["ZC-021"]["fix_summary"] = "Flagged watchdog trip and raised SafetyTriggerException on watchdog OOM abort to guarantee SAFETY_STOP"
ledger["ZC-021"]["verification_result"] = "Local tests pass"
ledger["ZC-021"]["notes"] = "Fixed in scripts/run_phase4_rl.py"

ledger["ZC-022"]["status"] = "fixed"
ledger["ZC-022"]["fix_summary"] = "Enforced 600s timeout raising TimeoutError on replay buffer wait to prevent loop else: completed stamping"
ledger["ZC-022"]["verification_result"] = "Local tests pass"
ledger["ZC-022"]["notes"] = "Fixed in scripts/run_phase4_rl.py"

ledger["ZC-034"]["status"] = "false_positive"
ledger["ZC-034"]["fix_summary"] = "5-tier precedence specification is explicitly pinned across codebase and tests as Defaults < Config < Preset < Env < CLI"
ledger["ZC-034"]["verification_result"] = "test_cli_coverage_and_config.py passes (5 passed)"
ledger["ZC-034"]["notes"] = "Preset overrides config file by design as CLI preset argument. Documented in WP-C6 report"

ledger["ZC-035"]["status"] = "fixed"
ledger["ZC-035"]["fix_summary"] = "Added --force flag and fail-fast check to prevent accidental overwrite of curated book"
ledger["ZC-035"]["verification_result"] = "Local CLI book test passes"
ledger["ZC-035"]["notes"] = "Fixed in python/cli/commands_book.py"

ledger["ZC-036"]["status"] = "fixed"
ledger["ZC-036"]["fix_summary"] = "Protected live_weights.pt, live_weights.pt.tmp, and all checkpoints registered in checkpoint_registry.json"
ledger["ZC-036"]["verification_result"] = "test_quarantine_cleanup.py passes"
ledger["ZC-036"]["notes"] = "Fixed in python/common/quarantine.py"

ledger["ZC-037"]["status"] = "fixed"
ledger["ZC-037"]["fix_summary"] = "Dynamically loads checkpoint_registry.json and protects all registered checkpoint filenames from pruning"
ledger["ZC-037"]["verification_result"] = "test_quarantine_cleanup.py passes"
ledger["ZC-037"]["notes"] = "Fixed in python/common/cleanup.py"

ledger["ZC-038"]["status"] = "needs_human"
ledger["ZC-038"]["fix_summary"] = "Calibration measurements discarded in calibrate_and_create_profile; locus is python/hardware/profile.py:160 outside WP-C6"
ledger["ZC-038"]["verification_result"] = "Pending permission to edit python/hardware/profile.py"
ledger["ZC-038"]["notes"] = "File python/hardware/profile.py outside WP-C6 boundary"

ledger["ZC-039"]["status"] = "fixed"
ledger["ZC-039"]["fix_summary"] = "Enforced pacing_target_step with max_reuse_ratio=8 in SoakTestOrchestrator"
ledger["ZC-039"]["verification_result"] = "Local checks pass"
ledger["ZC-039"]["notes"] = "Fixed in scripts/soak_test_runner.py"

ledger["ZC-040"]["status"] = "fixed"
ledger["ZC-040"]["fix_summary"] = "Loaded stm.bin, flipped rank coordinates, and swapped piece/castling planes when Black to move"
ledger["ZC-040"]["verification_result"] = "Local guardrails verification passes"
ledger["ZC-040"]["notes"] = "Fixed in scripts/verify_guardrails.py"

ledger["ZC-041"]["status"] = "fixed"
ledger["ZC-041"]["fix_summary"] = "Removed forged metadata and seeded genuine positions from real dataset into replay buffer"
ledger["ZC-041"]["verification_result"] = "Local lag measurement passes"
ledger["ZC-041"]["notes"] = "Fixed in scripts/measure_model_lag.py"

with open(ledger_path, "w", encoding="utf-8") as f:
    json.dump(ledger, f, indent=2)

# Regenerate LEDGER.md
rows = [
    "# ZeroPawn Audit Fix Ledger",
    "",
    "| ID | Severity | Section | File(s) | Status | Fix Summary | Verification Result | Notes |",
    "|---|---|---|---|---|---|---|---|"
]

for fid in sorted(ledger.keys(), key=lambda x: int(x.split("-")[1])):
    item = ledger[fid]
    files_str = "<br>".join(item["files"]) if item["files"] else item["locus"]
    title_esc = item["title"].replace("|", "\\|")
    summary_esc = item["fix_summary"].replace("|", "\\|")
    verif_esc = item["verification_result"].replace("|", "\\|")
    notes_esc = item["notes"].replace("|", "\\|")
    rows.append(
        f"| {item['id']} | {item['severity']} | {item['section']} | `{files_str}` | {item['status']} | {summary_esc} | {verif_esc} | {notes_esc} |"
    )

with open(ledger_md_path, "w", encoding="utf-8") as f:
    f.write("\n".join(rows) + "\n")

print("Successfully updated ledger and LEDGER.md")
