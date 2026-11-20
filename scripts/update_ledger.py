import json
import re
from pathlib import Path

def update_ledger(updates):
    ledger_json_path = Path("c:/Users/moham/Music/chess/chess-rl/audit-fixes/LEDGER.json")
    ledger_md_path = Path("c:/Users/moham/Music/chess/chess-rl/audit-fixes/LEDGER.md")

    data = json.loads(ledger_json_path.read_text(encoding="utf-8"))
    for iid, u in updates.items():
        if iid in data:
            data[iid]["status"] = u.get("status", data[iid].get("status"))
            data[iid]["fix_summary"] = u.get("fix_summary", data[iid].get("fix_summary"))
            data[iid]["verification_result"] = u.get("verification_result", data[iid].get("verification_result"))
            data[iid]["notes"] = u.get("notes", data[iid].get("notes"))
    ledger_json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    lines = ledger_md_path.read_text(encoding="utf-8").splitlines()
    new_lines = []
    for line in lines:
        matched = False
        for iid, u in updates.items():
            pattern = rf"^\|\s*{iid}\s*\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|$"
            m = re.match(pattern, line.strip())
            if m:
                sev = m.group(1).strip()
                sec = m.group(2).strip()
                fls = m.group(3).strip()
                st = u.get("status", m.group(4).strip())
                fix = u.get("fix_summary", m.group(5).strip())
                ver = u.get("verification_result", m.group(6).strip())
                notes = u.get("notes", m.group(7).strip())
                new_lines.append(f"| {iid} | {sev} | {sec} | {fls} | {st} | {fix} | {ver} | {notes} |")
                matched = True
                break
        if not matched:
            new_lines.append(line)
    ledger_md_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    print(f"Updated {len(updates)} entries in LEDGER.md and LEDGER.json.")

if __name__ == "__main__":
    wp_m05_updates = {
        "ZC-191": {
            "status": "fixed",
            "fix_summary": "Skip empty move lists in EPD and PGN ingestion in build_book.py and opening_book.py",
            "verification_result": "PASS (pytest tests/test_wp_m05_remediation.py)",
            "notes": "WP-M05-BOOK report at audit-fixes/reports/WP-M05-BOOK.md"
        },
        "ZC-192": {
            "status": "fixed",
            "fix_summary": "Assign un-evaluated moves neutral prior dynamic centipawn score to avoid outranking evaluated negative moves",
            "verification_result": "PASS (pytest tests/test_wp_m05_remediation.py)",
            "notes": "WP-M05-BOOK report at audit-fixes/reports/WP-M05-BOOK.md"
        },
        "ZC-193": {
            "status": "fixed",
            "fix_summary": "Weight book branch selection by game frequency and mainline depth in build_book.py",
            "verification_result": "PASS (pytest tests/test_wp_m05_remediation.py)",
            "notes": "WP-M05-BOOK report at audit-fixes/reports/WP-M05-BOOK.md"
        },
        "ZC-194": {
            "status": "fixed",
            "fix_summary": "Use itertools.cycle on secondary data loader in train_opening_policy.py to prevent dropping batches",
            "verification_result": "PASS (pytest tests/test_wp_m05_remediation.py)",
            "notes": "WP-M05-BOOK report at audit-fixes/reports/WP-M05-BOOK.md"
        },
        "ZC-210": {
            "status": "fixed",
            "fix_summary": "Permit resuming from own checkpoint directory in train_opening_policy.py by matching resolved paths",
            "verification_result": "PASS (pytest tests/test_wp_m05_remediation.py)",
            "notes": "WP-M05-BOOK report at audit-fixes/reports/WP-M05-BOOK.md"
        },
        "ZC-212": {
            "status": "fixed",
            "fix_summary": "Check torch.isfinite on clip_grad_norm_ and skip optimizer.step() if non-finite",
            "verification_result": "PASS (pytest tests/test_wp_m05_remediation.py)",
            "notes": "WP-M05-BOOK report at audit-fixes/reports/WP-M05-BOOK.md"
        },
        "ZC-244": {
            "status": "fixed",
            "fix_summary": "Instantiate independent DataLoader generators with deterministic seed offsets",
            "verification_result": "PASS (pytest tests/test_wp_m05_remediation.py)",
            "notes": "WP-M05-BOOK report at audit-fixes/reports/WP-M05-BOOK.md"
        }
    }
    update_ledger(wp_m05_updates)
