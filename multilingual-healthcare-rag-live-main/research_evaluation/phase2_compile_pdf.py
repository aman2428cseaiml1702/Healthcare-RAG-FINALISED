"""
Compile FINAL_RESEARCH_FINDINGS.md into FINAL_RESEARCH_FINDINGS.pdf via Headless Chromium
========================================================================================
"""

import os
import sys
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASE2_DIR = HERE / "phase2"
MD_PATH = PHASE2_DIR / "FINAL_RESEARCH_FINDINGS.md"
PDF_PATH = PHASE2_DIR / "FINAL_RESEARCH_FINDINGS.pdf"
HTML_PATH = PHASE2_DIR / "temp_findings.html"

CHROME_BIN = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
if not os.path.exists(CHROME_BIN):
    CHROME_BIN = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def markdown_to_html(md_text: str) -> str:
    lines = md_text.split("\n")
    html_lines = []
    in_table = False
    in_code = False
    table_rows = []

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("```"):
            if in_code:
                html_lines.append("</pre>")
                in_code = False
            else:
                html_lines.append("<pre><code>")
                in_code = True
            continue

        if in_code:
            html_lines.append(line.replace("<", "&lt;").replace(">", "&gt;"))
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            parts = [p.strip() for p in stripped.split("|")[1:-1]]
            if not in_table:
                in_table = True
                table_rows = [parts]
            else:
                if all(set(p).issubset({"-", ":", " "}) for p in parts):
                    pass
                else:
                    table_rows.append(parts)
            continue
        elif in_table:
            in_table = False
            html_lines.append("<table class='academic-table'>")
            if table_rows:
                html_lines.append("<thead><tr>")
                for h in table_rows[0]:
                    html_lines.append(f"<th>{h}</th>")
                html_lines.append("</tr></thead><tbody>")
                for r in table_rows[1:]:
                    html_lines.append("<tr>")
                    for cell in r:
                        c_fmt = cell.replace("**", "<strong>", 1).replace("**", "</strong>", 1)
                        c_fmt = c_fmt.replace("*", "<em>", 1).replace("*", "</em>", 1)
                        html_lines.append(f"<td>{c_fmt}</td>")
                    html_lines.append("</tr>")
                html_lines.append("</tbody>")
            html_lines.append("</table>")
            table_rows = []

        if stripped.startswith("### "):
            html_lines.append(f"<h3>{stripped[4:]}</h3>")
        elif stripped.startswith("## "):
            html_lines.append(f"<h2>{stripped[3:]}</h2>")
        elif stripped.startswith("# "):
            html_lines.append(f"<h1>{stripped[2:]}</h1>")
        elif stripped.startswith("---"):
            html_lines.append("<hr/>")
        elif stripped.startswith("* "):
            html_lines.append(f"<li>{stripped[2:]}</li>")
        elif stripped:
            l_fmt = line
            while "**" in l_fmt:
                l_fmt = l_fmt.replace("**", "<strong>", 1).replace("**", "</strong>", 1)
            while "`" in l_fmt:
                l_fmt = l_fmt.replace("`", "<code>", 1).replace("`", "</code>", 1)
            html_lines.append(f"<p>{l_fmt}</p>")
        else:
            html_lines.append("<br/>")

    if in_table and table_rows:
        html_lines.append("<table class='academic-table'><thead><tr>")
        for h in table_rows[0]:
            html_lines.append(f"<th>{h}</th>")
        html_lines.append("</tr></thead><tbody>")
        for r in table_rows[1:]:
            html_lines.append("<tr>")
            for cell in r:
                html_lines.append(f"<td>{cell}</td>")
            html_lines.append("</tr>")
        html_lines.append("</tbody></table>")

    return "\n".join(html_lines)


def compile_pdf():
    print("=" * 75)
    print("  COMPILING FINAL_RESEARCH_FINDINGS.pdf VIA HEADLESS CHROMIUM")
    print(f"  Source Markdown: {MD_PATH}")
    print(f"  Target PDF:      {PDF_PATH}")
    print("=" * 75)

    with open(MD_PATH, "r", encoding="utf-8") as f:
        md_content = f.read()

    body_html = markdown_to_html(md_content)

    html_template = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<title>Evidence-Grounded Multilingual Healthcare Misinformation Verification</title>
<style>
    @page {{
        size: A4;
        margin: 18mm 16mm 20mm 16mm;
        @bottom-right {{
            content: counter(page);
        }}
    }}
    body {{
        font-family: 'Times New Roman', Times, 'DejaVu Serif', serif;
        font-size: 10pt;
        line-height: 1.42;
        color: #111827;
        background-color: #ffffff;
        margin: 0;
        padding: 0;
    }}
    h1 {{
        font-size: 17pt;
        font-weight: bold;
        text-align: center;
        margin-top: 0;
        margin-bottom: 12px;
        line-height: 1.25;
        color: #0f172a;
    }}
    h2 {{
        font-size: 12.5pt;
        font-weight: bold;
        border-bottom: 1.5px solid #22577A;
        padding-bottom: 4px;
        margin-top: 22px;
        margin-bottom: 8px;
        color: #22577A;
        page-break-after: avoid;
    }}
    h3 {{
        font-size: 10.5pt;
        font-weight: bold;
        margin-top: 14px;
        margin-bottom: 6px;
        color: #16839B;
        page-break-after: avoid;
    }}
    p {{
        margin: 0 0 7px 0;
        text-align: justify;
    }}
    hr {{
        border: 0;
        border-top: 0.8px solid #cbd5e1;
        margin: 14px 0;
    }}
    table.academic-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 8.5pt;
        margin: 10px 0 14px 0;
        page-break-inside: avoid;
    }}
    table.academic-table th {{
        border-top: 2px solid #0f172a;
        border-bottom: 1.5px solid #0f172a;
        background-color: #f8fafc;
        padding: 5px 7px;
        font-weight: bold;
        text-align: left;
        color: #0f172a;
    }}
    table.academic-table td {{
        border-bottom: 1px solid #e2e8f0;
        padding: 4px 7px;
        vertical-align: top;
    }}
    table.academic-table tr:last-child td {{
        border-bottom: 2px solid #0f172a;
    }}
    pre {{
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 4px;
        padding: 8px 12px;
        font-family: 'Courier New', Courier, monospace;
        font-size: 7.5pt;
        overflow-x: auto;
        page-break-inside: avoid;
    }}
    code {{
        font-family: 'Courier New', Courier, monospace;
        font-size: 8.5pt;
        background-color: #f1f5f9;
        padding: 1px 3px;
        border-radius: 2px;
    }}
    li {{
        margin-bottom: 3px;
    }}
</style>
</head>
<body>
{body_html}
</body>
</html>
"""
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html_template)

    cmd = [
        CHROME_BIN,
        "--headless=new",
        "--no-sandbox",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        str(HTML_PATH)
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and os.path.exists(PDF_PATH):
        size_kb = os.path.getsize(PDF_PATH) / 1024
        print(f"  [SUCCESS] Generated FINAL_RESEARCH_FINDINGS.pdf -> {PDF_PATH} ({size_kb:.1f} KB)")
    else:
        print(f"  [ERROR] PDF compilation failed: {res.stderr}")


if __name__ == "__main__":
    compile_pdf()
