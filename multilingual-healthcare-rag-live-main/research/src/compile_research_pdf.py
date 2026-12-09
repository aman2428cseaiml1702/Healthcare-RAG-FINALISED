"""
Compiles research/reports/RESEARCH_PAPER_COMPLETE_FINDINGS.md into
research/reports/RESEARCH_PAPER_COMPLETE_FINDINGS.pdf via headless Chrome/Edge.
"""

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
REPORTS_DIR = ROOT / "research" / "reports"
MD_PATH = REPORTS_DIR / "RESEARCH_PAPER_COMPLETE_FINDINGS_FINAL.md"
PDF_PATH = REPORTS_DIR / "RESEARCH_PAPER_COMPLETE_FINDINGS_FINAL.pdf"
HTML_PATH = REPORTS_DIR / "temp_findings.html"

CHROME_BIN = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
if not os.path.exists(CHROME_BIN):
    CHROME_BIN = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def md_to_html(md_text: str) -> str:
    lines = md_text.split("\n")
    out = []
    in_table = False
    rows = []
    for line in lines:
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            parts = [p.strip() for p in s.split("|")[1:-1]]
            if not in_table:
                in_table = True
                rows = [parts]
            elif not all(set(p).issubset({"-", ":", " "}) for p in parts):
                rows.append(parts)
            continue
        elif in_table:
            in_table = False
            out.append("<table class='academic-table'><thead><tr>" + "".join(f"<th>{h}</th>" for h in rows[0]) + "</tr></thead><tbody>")
            for r in rows[1:]:
                out.append("<tr>" + "".join(f"<td>{c.replace('**', '<b>', 1).replace('**', '</b>', 1)}</td>" for c in r) + "</tr>")
            out.append("</tbody></table>")
            rows = []

        if s.startswith("### "):
            out.append(f"<h3>{s[4:]}</h3>")
        elif s.startswith("## "):
            out.append(f"<h2>{s[3:]}</h2>")
        elif s.startswith("# "):
            out.append(f"<h1>{s[2:]}</h1>")
        elif s.startswith("---"):
            out.append("<hr/>")
        elif s.startswith("- ") or s.startswith("* "):
            txt = s[2:]
            while "**" in txt:
                txt = txt.replace("**", "<b>", 1).replace("**", "</b>", 1)
            out.append(f"<li>{txt}</li>")
        elif s:
            txt = line
            while "**" in txt:
                txt = txt.replace("**", "<b>", 1).replace("**", "</b>", 1)
            while "`" in txt:
                txt = txt.replace("`", "<code>", 1).replace("`", "</code>", 1)
            out.append(f"<p>{txt}</p>")
    if in_table and rows:
        out.append("<table class='academic-table'><thead><tr>" + "".join(f"<th>{h}</th>" for h in rows[0]) + "</tr></thead><tbody>")
        for r in rows[1:]:
            out.append("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
        out.append("</tbody></table>")
    return "\n".join(out)


def main():
    body = md_to_html(MD_PATH.read_text(encoding="utf-8"))
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/><style>
@page {{ size: A4; margin: 18mm 16mm; }}
body {{ font-family: 'Times New Roman', serif; font-size: 10pt; line-height: 1.4; color: #111827; }}
h1 {{ font-size: 16pt; text-align: center; color: #0f172a; }}
h2 {{ font-size: 12pt; border-bottom: 1.2px solid #22577A; color: #22577A; margin-top: 16px; }}
h3 {{ font-size: 10.5pt; color: #16839B; margin-top: 10px; }}
table.academic-table {{ width: 100%; border-collapse: collapse; font-size: 8.5pt; margin: 10px 0; page-break-inside: avoid; }}
table.academic-table th {{ border-top: 2px solid #0f172a; border-bottom: 1.5px solid #0f172a; background: #f8fafc; padding: 4px 6px; text-align: left; }}
table.academic-table td {{ border-bottom: 1px solid #e2e8f0; padding: 4px 6px; }}
table.academic-table tr:last-child td {{ border-bottom: 2px solid #0f172a; }}
code {{ font-family: monospace; font-size: 8.5pt; background: #f1f5f9; padding: 1px 3px; }}
</style></head><body>{body}</body></html>"""
    HTML_PATH.write_text(html, encoding="utf-8")
    subprocess.run([CHROME_BIN, "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={PDF_PATH}", str(HTML_PATH)], check=True)
    print(f"[SAVED] {PDF_PATH} ({os.path.getsize(PDF_PATH)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
