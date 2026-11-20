import os
import json

PROJECT_ROOT = r"c:\Users\moham\Music\chess\chess-rl"
ledger_path = os.path.join(PROJECT_ROOT, "audit-fixes", "ledger.json")
ledger_md_path = os.path.join(PROJECT_ROOT, "audit-fixes", "LEDGER.md")

with open(ledger_path, "r", encoding="utf-8") as f:
    ledger = json.load(f)

# WP-C2 updates
updates = {
    "ZC-005": {"status": "fixed", "summary": "Added 'stm.bin' to REQUIRED_ARRAYS", "notes": "WP-C2 report: audit-fixes/reports/WP-C2.md"},
    "ZC-006": {"status": "false_positive", "summary": "Already raises ValueError for corrupt outcomes", "notes": "WP-C2 report"},
    "ZC-007": {"status": "false_positive", "summary": "Syzygy classification handled by role/kind", "notes": "WP-C2 report"},
    "ZC-008": {"status": "fixed", "summary": "Removed train-to-val position copying", "notes": "WP-C2 report"},
    "ZC-009": {"status": "false_positive", "summary": "Checkmate resolved before flushing chunks", "notes": "WP-C2 report"},
    "ZC-010": {"status": "needs_human", "summary": "Locus not in owned files", "notes": "WP-C2 report"},
    "ZC-011": {"status": "fixed", "summary": "Adjusted ply parity relative to puzzle start", "notes": "WP-C2 report"},
    "ZC-012": {"status": "false_positive", "summary": "blend_targets avoids blending for Syzygy", "notes": "WP-C2 report"},
    "ZC-013": {"status": "false_positive", "summary": "Ply already correctly set", "notes": "WP-C2 report"},
    "ZC-015": {"status": "needs_human", "summary": "Locus not in owned files", "notes": "WP-C2 report"},
}

for fid, data in updates.items():
    ledger[fid].update({"status": data["status"], "fix_summary": data["summary"], "notes": data["notes"], "verification_result": "Pending Independent Verifier"})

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
    summary_esc = str(item["fix_summary"]).replace("|", "\\|")
    verif_esc = str(item["verification_result"]).replace("|", "\\|")
    notes_esc = str(item["notes"]).replace("|", "\\|")
    rows.append(
        f"| {item['id']} | {item['severity']} | {item['section']} | `{files_str}` | {item['status']} | {summary_esc} | {verif_esc} | {notes_esc} |"
    )

with open(ledger_md_path, "w", encoding="utf-8") as f:
    f.write("\n".join(rows) + "\n")

print("Successfully updated ledger and LEDGER.md for WP-C2")
