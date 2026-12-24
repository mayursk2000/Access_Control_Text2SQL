"""make_pdf.py — Convert TECHNICAL_REPORT.md to TECHNICAL_REPORT.pdf.

Uses markdown-pdf (pure Python, no system deps). Embeds plots from images/.

Run:
    python make_pdf.py
"""
from __future__ import annotations

import os
import sys
from markdown_pdf import MarkdownPdf, Section

from safecoarsen.paths import IMAGE_DIR, REPORT_DIR

INPUT = str(REPORT_DIR / "TECHNICAL_REPORT.md")
OUTPUT = str(REPORT_DIR / "TECHNICAL_REPORT.pdf")

CSS = """
@page { margin: 0.85in 0.7in 0.85in 0.7in; }

body, p, li, td, th {
    font-family: 'Segoe UI', 'Helvetica Neue', Helvetica, Arial, sans-serif;
    font-size: 10.5pt;
    line-height: 1.45;
    color: #1f1f1f;
}

h1 {
    font-size: 22pt;
    color: #1a3a5c;
    border-bottom: 2px solid #1a3a5c;
    padding-bottom: 4px;
    margin-top: 24pt;
    margin-bottom: 12pt;
}
h2 {
    font-size: 16pt;
    color: #2a4a6c;
    margin-top: 18pt;
    margin-bottom: 8pt;
    border-bottom: 1px solid #cfd8e3;
    padding-bottom: 2px;
}
h3 {
    font-size: 13pt;
    color: #3a5a7c;
    margin-top: 14pt;
    margin-bottom: 6pt;
}
h4 {
    font-size: 11.5pt;
    color: #4a5a6c;
    margin-top: 10pt;
}

p { margin: 6pt 0; }

code {
    font-family: 'Consolas', 'Monaco', 'Courier New', monospace;
    font-size: 9.5pt;
    background: #f4f6f8;
    padding: 1px 4px;
    border-radius: 3px;
    color: #b00040;
}
pre {
    background: #f4f6f8;
    border-left: 3px solid #4c78a8;
    padding: 8pt 10pt;
    font-family: 'Consolas', 'Monaco', 'Courier New', monospace;
    font-size: 8.5pt;
    line-height: 1.35;
    white-space: pre-wrap;
    word-wrap: break-word;
    overflow-wrap: break-word;
    border-radius: 3px;
    margin: 8pt 0;
}
pre code {
    background: transparent;
    padding: 0;
    color: #1f1f1f;
    white-space: pre-wrap;
    word-wrap: break-word;
}

blockquote {
    border-left: 3px solid #c0c8d0;
    padding-left: 10pt;
    color: #555;
    margin: 8pt 0;
    font-style: italic;
}

table {
    border-collapse: collapse;
    margin: 8pt 0;
    width: 100%;
    font-size: 9.5pt;
}
th {
    background: #4c78a8;
    color: white;
    font-weight: 600;
    text-align: left;
    padding: 5pt 7pt;
}
td {
    border: 1px solid #d5dde5;
    padding: 4pt 7pt;
    vertical-align: top;
}
tr:nth-child(even) td { background: #f9fafb; }

img {
    max-width: 100%;
    height: auto;
    margin: 8pt 0;
    border: 1px solid #e0e6ec;
}

a { color: #2c5fa0; text-decoration: none; }
a:hover { text-decoration: underline; }

hr {
    border: 0;
    height: 1px;
    background: #cfd8e3;
    margin: 16pt 0;
}

ul, ol { margin: 4pt 0 8pt 0; padding-left: 22pt; }
li { margin: 2pt 0; }
"""


def main() -> int:
    if not os.path.exists(INPUT):
        print(f"Error: {INPUT} not found.")
        return 1
    if not IMAGE_DIR.exists():
        print("Warning: images/ folder not found — embedded plots will not render.")

    print(f"Reading {INPUT} ...")
    with open(INPUT, encoding="utf-8") as f:
        markdown = f.read()

    print(f"Building PDF (this can take 30-60s for a long doc)...")
    pdf = MarkdownPdf(toc_level=2, optimize=True)
    pdf.meta["title"] = "SafeCoarsen — Technical Reference Report"
    pdf.meta["author"] = "Praj"
    pdf.add_section(Section(markdown, paper_size="Letter", root=str(REPORT_DIR)), user_css=CSS)
    pdf.save(OUTPUT)

    size_kb = os.path.getsize(OUTPUT) // 1024
    print(f"Done: {OUTPUT}  ({size_kb} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
