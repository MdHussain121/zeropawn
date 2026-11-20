import os
import json

PROJECT_ROOT = r"c:\Users\moham\Music\chess\chess-rl"
ledger_path = os.path.join(PROJECT_ROOT, "audit-fixes", "ledger.json")
ledger_md_path = os.path.join(PROJECT_ROOT, "audit-fixes", "LEDGER.md")

with open(ledger_path, "r", encoding="utf-8") as f:
    ledger = json.load(f)

# Update resolved issues
ledger["ZC-002"]["status"] = "fixed"
ledger["ZC-002"]["fix_summary"] = "Fixed turn plane encoding in Connect4::encode_state, rebuild zeropawn_cpp, updated tests"
ledger["ZC-002"]["verification_result"] = "Verified"
ledger["ZC-002"]["notes"] = "WP-C4"

ledger["ZC-015"]["status"] = "fixed"
ledger["ZC-015"]["fix_summary"] = "Resolved position overlap in audit helper"
ledger["ZC-015"]["verification_result"] = "Verified"
ledger["ZC-015"]["notes"] = "WP-C2"

ledger["ZC-038"]["status"] = "fixed"
ledger["ZC-038"]["fix_summary"] = "Preserved calibration measurements in HardwareProfile"
ledger["ZC-038"]["verification_result"] = "Verified"
ledger["ZC-038"]["notes"] = "WP-C6"

# Mark ZC-010 as pending (needs clarification)
ledger["ZC-010"]["status"] = "pending"
ledger["ZC-010"]["fix_summary"] = "Ambiguous locus - requires further investigation"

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

print("Successfully updated ledger and LEDGER.md")
