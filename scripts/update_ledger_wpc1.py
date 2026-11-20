import os
import json

PROJECT_ROOT = r"c:\Users\moham\Music\chess\chess-rl"
ledger_path = os.path.join(PROJECT_ROOT, "audit-fixes", "ledger.json")
ledger_md_path = os.path.join(PROJECT_ROOT, "audit-fixes", "LEDGER.md")

with open(ledger_path, "r", encoding="utf-8") as f:
    ledger = json.load(f)

# WP-C1 updates
ledger["ZC-001"]["status"] = "false_positive"
ledger["ZC-001"]["fix_summary"] = "Remediated by existing validation logic in ChessGame::apply_action (throws exception)"
ledger["ZC-001"]["verification_result"] = "Verified by reproduction script"
ledger["ZC-001"]["notes"] = "WP-C1 report at audit-fixes/reports/WP-C1.md"

ledger["ZC-003"]["status"] = "false_positive"
ledger["ZC-003"]["fix_summary"] = "Remediated by existing pybind11 c_style flags and stride checks in bindings.cpp"
ledger["ZC-003"]["verification_result"] = "Verified by code inspection"
ledger["ZC-003"]["notes"] = "WP-C1 report at audit-fixes/reports/WP-C1.md"

ledger["ZC-004"]["status"] = "false_positive"
ledger["ZC-004"]["fix_summary"] = "Remediated by removal of const_cast"
ledger["ZC-004"]["verification_result"] = "Verified by source search"
ledger["ZC-004"]["notes"] = "WP-C1 report at audit-fixes/reports/WP-C1.md"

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

print("Successfully updated ledger and LEDGER.md for WP-C1")
