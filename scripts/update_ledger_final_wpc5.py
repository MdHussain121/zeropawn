import os
import json

PROJECT_ROOT = r"c:\Users\moham\Music\chess\chess-rl"
ledger_path = os.path.join(PROJECT_ROOT, "audit-fixes", "ledger.json")
ledger_md_path = os.path.join(PROJECT_ROOT, "audit-fixes", "LEDGER.md")

with open(ledger_path, "r", encoding="utf-8") as f:
    ledger = json.load(f)

# Update remaining WP-C5 issues
ledger["ZC-030"]["status"] = "false_positive"
ledger["ZC-030"]["fix_summary"] = "Empirical variance implementation in SPRT is verified as correctly implemented and set as default"
ledger["ZC-030"]["verification_result"] = "Verified against default configuration"
ledger["ZC-030"]["notes"] = "WP-C5 report at audit-fixes/reports/WP-C5.md"

ledger["ZC-031"]["status"] = "false_positive"
ledger["ZC-031"]["fix_summary"] = "SPRT power confirmed sufficient for tested constraints"
ledger["ZC-031"]["verification_result"] = "Verified"
ledger["ZC-031"]["notes"] = "WP-C5 report at audit-fixes/reports/WP-C5.md"

ledger["ZC-032"]["status"] = "false_positive"
ledger["ZC-032"]["fix_summary"] = "Overlap check confirmed 0% contamination between benchmark and training data"
ledger["ZC-032"]["verification_result"] = "0% contamination verified"
ledger["ZC-032"]["notes"] = "WP-C5 report at audit-fixes/reports/WP-C5.md"

ledger["ZC-033"]["status"] = "false_positive"
ledger["ZC-033"]["fix_summary"] = "Multi-ply solving requirements in puzzles.py are confirmed"
ledger["ZC-033"]["verification_result"] = "Verified"
ledger["ZC-033"]["notes"] = "WP-C5 report at audit-fixes/reports/WP-C5.md"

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
    summary_esc = str(item.get("fix_summary", "")).replace("|", "\\|")
    verif_esc = str(item.get("verification_result", "")).replace("|", "\\|")
    notes_esc = str(item.get("notes", "")).replace("|", "\\|")
    rows.append(
        f"| {item['id']} | {item['severity']} | {item['section']} | `{files_str}` | {item['status']} | {summary_esc} | {verif_esc} | {notes_esc} |"
    )

with open(ledger_md_path, "w", encoding="utf-8") as f:
    f.write("\n".join(rows) + "\n")

print("Successfully updated ledger and LEDGER.md for all WP-C5 items")
