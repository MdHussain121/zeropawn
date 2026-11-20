import os
import json

PROJECT_ROOT = r"c:\Users\moham\Music\chess\chess-rl"
with open(os.path.join(PROJECT_ROOT, "audit-fixes", "ledger.json"), "r", encoding="utf-8") as f:
    findings = json.load(f)

packages = {
    "WP-C1": ["ZC-001", "ZC-003", "ZC-004"],
    "WP-C2": ["ZC-005", "ZC-006", "ZC-007", "ZC-008", "ZC-009", "ZC-010", "ZC-011", "ZC-012", "ZC-013", "ZC-015"],
    "WP-C3": ["ZC-014", "ZC-018", "ZC-019"],
    "WP-C4": ["ZC-002", "ZC-016", "ZC-017", "ZC-020", "ZC-023", "ZC-025", "ZC-026", "ZC-027"],
    "WP-C5": ["ZC-024", "ZC-028", "ZC-029", "ZC-030", "ZC-031", "ZC-032", "ZC-033"],
    "WP-C6": ["ZC-021", "ZC-022", "ZC-034", "ZC-035", "ZC-036", "ZC-037", "ZC-038", "ZC-039", "ZC-040", "ZC-041"],
}

briefs_dir = os.path.join(PROJECT_ROOT, "audit-fixes", "briefs")
os.makedirs(briefs_dir, exist_ok=True)

for pkg_id, ids in packages.items():
    brief_lines = [
        f"# Subagent Fixer Brief: Work Package {pkg_id}",
        f"Working Directory: {PROJECT_ROOT}",
        f"Output Report File: audit-fixes/reports/{pkg_id}.md",
        "",
        "## Instructions for Fixer Subagent",
        "1. You own ONLY the files associated with your package. Do NOT edit any files outside your ownership.",
        "2. For EACH issue assigned below:",
        "   a. FIRST reproduce or confirm the issue still exists at the locus specified. If it is already fixed or false positive, report that with evidence.",
        "   b. Make the minimal correct fix for the root cause. No refactors, no unrelated cleanups, no scope creep.",
        "   c. Follow existing code style and conventions.",
        "   d. Run relevant tests / lint / build for the files touched.",
        f"3. Write your report to audit-fixes/reports/{pkg_id}.md with:",
        "   - Per issue: ID, status (fixed / false_positive / needs_human), files touched, diff summary, explanation of why this resolves the root cause, and verification evidence.",
        "4. Reply with a short summary when done.",
        "",
        "## Assigned Issues Detail:",
        ""
    ]
    for fid in ids:
        f = findings[fid]
        brief_lines.append(f"### Issue {fid}: {f['title']}")
        brief_lines.append(f"- **Severity**: {f['severity']}")
        brief_lines.append(f"- **Locus**: {f['locus']}")
        brief_lines.append(f"- **Section/Aliases**: {f['section']} / {f['aliases']}")
        brief_lines.append("")
        brief_lines.append(f["detail"])
        brief_lines.append("\n---\n")

    brief_path = os.path.join(briefs_dir, f"brief_{pkg_id}.txt")
    with open(brief_path, "w", encoding="utf-8") as bf:
        bf.write("\n".join(brief_lines))
    print(f"Wrote {brief_path} ({len(ids)} issues)")
