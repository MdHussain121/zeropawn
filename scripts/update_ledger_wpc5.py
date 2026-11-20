import os
import json

PROJECT_ROOT = r"c:\Users\moham\Music\chess\chess-rl"
ledger_path = os.path.join(PROJECT_ROOT, "audit-fixes", "ledger.json")
ledger_md_path = os.path.join(PROJECT_ROOT, "audit-fixes", "LEDGER.md")

with open(ledger_path, "r", encoding="utf-8") as f:
    ledger = json.load(f)

# WP-C5 updates
ledger["ZC-028"]["status"] = "fixed"
ledger["ZC-028"]["fix_summary"] = "Differentiated engine timeouts from crashes to prevent incorrect forfeit win awards"
ledger["ZC-028"]["verification_result"] = "Confirmed with simulated crash"
ledger["ZC-028"]["notes"] = "Fixed in python/eval/match_runner.py"

ledger["ZC-029"]["status"] = "fixed"
ledger["ZC-029"]["fix_summary"] = "Discarding opening pair symmetrically if any game is capped or incomplete"
ledger["ZC-029"]["verification_result"] = "Symmetric scoring confirmed"
ledger["ZC-029"]["notes"] = "Fixed in python/eval/match_runner.py"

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

print("Successfully updated ledger and LEDGER.md for WP-C5")
