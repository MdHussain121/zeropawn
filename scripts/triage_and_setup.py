import os
import re
import json
from collections import defaultdict, Counter

PROJECT_ROOT = r"c:\Users\moham\Music\chess\chess-rl"
AUDIT_REPORT_PATH = os.path.join(PROJECT_ROOT, "docs", "zeropawn_audit_report.md")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "audit-fixes")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "reports"), exist_ok=True)

with open(AUDIT_REPORT_PATH, "r", encoding="utf-8") as f:
    text = f.read()

# 1. Parse Part 2 table
part2_match = re.search(r"## Part 2 — Consolidated register \(deduped\)(.*?)(?=## Part 3)", text, re.DOTALL)
lines = part2_match.group(1).strip().splitlines()
data_lines = [l for l in lines if l.startswith("|") and not l.startswith("| ZC-ID") and not l.startswith("|:")]

findings = {}
for l in data_lines:
    parts = [p.strip() for p in l.split("|")[1:-1]]
    if len(parts) >= 8:
        zc_id = parts[0].replace("*", "")
        if zc_id.startswith("ZC-"):
            locus_clean = parts[5].replace("`", "").strip()
            # Split files
            raw_files = [x.strip() for x in locus_clean.split(",")]
            file_list = []
            for rf in raw_files:
                fn = rf.split(":")[0].strip()
                if fn and fn not in file_list:
                    file_list.append(fn)

            findings[zc_id] = {
                "id": zc_id,
                "title": parts[1],
                "severity": parts[2],
                "confidence": parts[3],
                "tag": parts[4],
                "locus": locus_clean,
                "files": file_list,
                "section": parts[6],
                "aliases": parts[7],
                "status": "pending",
                "fix_summary": "",
                "verification_result": "",
                "notes": "",
                "detail": ""
            }

print(f"Parsed {len(findings)} findings from Part 2.")

# 2. Extract detailed sections from Part 3
part3_match = re.search(r"## Part 3 — Findings in detail(.*)", text, re.DOTALL)
p3_text = part3_match.group(1)

sections = re.split(r"(?=(?:###\s+\*?\*?ZC-\d+|- \*\*ZC-\d+))", p3_text)
matched_details = 0
for sec in sections:
    m = re.match(r"(?:###\s+\*?\*?(ZC-\d+)|-\s+\*\*(ZC-\d+))", sec.strip())
    if m:
        zid = m.group(1) or m.group(2)
        if zid in findings:
            findings[zid]["detail"] = sec.strip()
            matched_details += 1

print(f"Matched detailed descriptions for {matched_details} findings.")

# Save ledger JSON
with open(os.path.join(OUTPUT_DIR, "ledger.json"), "w", encoding="utf-8") as f:
    json.dump(findings, f, indent=2)

# Generate LEDGER.md
ledger_md_rows = [
    "# ZeroPawn Audit Fix Ledger",
    "",
    "| ID | Severity | Section | File(s) | Status | Fix Summary | Verification Result | Notes |",
    "|---|---|---|---|---|---|---|---|"
]

for fid in sorted(findings.keys(), key=lambda x: int(x.split("-")[1])):
    f = findings[fid]
    files_str = "<br>".join(f["files"]) if f["files"] else f["locus"]
    # Escape pipes in title/summary
    title_esc = f["title"].replace("|", "\\|")
    ledger_md_rows.append(
        f"| {f['id']} | {f['severity']} | {f['section']} | `{files_str}` | {f['status']} | {f['fix_summary']} | {f['verification_result']} | {f['notes']} |"
    )

with open(os.path.join(OUTPUT_DIR, "LEDGER.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(ledger_md_rows) + "\n")

print(f"Wrote {len(findings)} rows to {os.path.join(OUTPUT_DIR, 'LEDGER.md')}")
