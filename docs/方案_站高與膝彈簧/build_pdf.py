"""README.md + 扭簧裝配/README.md (含 Blender 圖) → 方案_站高與膝彈簧.pdf

用法 (工作資料/雙足輪式_v1 底下):
    C:/Users/ag133/anaconda3/python.exe docs/方案_站高與膝彈簧/build_pdf.py
步驟: markdown (base 環境有) → report.html; 再呼叫 cadskills 環境的 Playwright (Chromium) 印成 A4 PDF, 頁尾有頁碼。
"""
import re
import subprocess
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
SRC = HERE / "README.md"
ASM = HERE / "扭簧裝配" / "README.md"     # 附錄: 扭簧裝配方案 (圖路徑改成相對本資料夾)
HTML = HERE / "report.html"
PDF = HERE / "方案_站高與膝彈簧.pdf"
PLAYWRIGHT_PY = r"C:/Users/ag133/anaconda3/envs/cadskills/python.exe"

CSS = """
@page { size: A4; margin: 16mm 15mm 18mm 15mm; }
body { font-family: "Noto Sans TC", "Microsoft JhengHei", sans-serif; font-size: 9.6pt; line-height: 1.55; color: #1d2329; }
h1 { font-size: 17pt; margin: 0 0 6pt; padding-bottom: 6pt; border-bottom: 2px solid #2f6f9f; }
h2 { font-size: 13pt; margin: 16pt 0 6pt; color: #234f73; border-left: 4px solid #2f6f9f; padding-left: 6pt; page-break-after: avoid; }
h3 { font-size: 11pt; margin: 12pt 0 4pt; color: #234f73; page-break-after: avoid; }
blockquote { margin: 6pt 0; padding: 6pt 10pt; background: #f1f6fa; border-left: 3px solid #8fb3cf; color: #33414d; }
blockquote p { margin: 2pt 0; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 8pt; font-size: 8.6pt; page-break-inside: avoid; }
th, td { border: 1px solid #c9d3dc; padding: 3pt 5pt; vertical-align: top; }
th { background: #e6eef5; font-weight: 600; }
tr:nth-child(even) td { background: #fafcfd; }
code { font-family: "Cascadia Mono", Consolas, monospace; font-size: 8.4pt; background: #eef2f5; padding: 0 2pt; border-radius: 2pt; }
ul, ol { margin: 4pt 0; padding-left: 18pt; }
li { margin: 1.5pt 0; }
p { margin: 4pt 0; }
img { max-width: 100%; height: auto; display: block; margin: 4pt auto; }
td img { margin: 0 auto; }
.appendix { page-break-before: always; }
"""

FOOTER = """
<div style="width:100%; font-family:'Noto Sans TC','Microsoft JhengHei',sans-serif; font-size:7pt; color:#8a9097;
            padding:0 15mm; display:flex; justify-content:space-between;">
  <span>雙足輪式 v1 · 站高與膝彈簧方案（第 3 版）＋ 扭簧裝配（概念，審查中）</span>
  <span><span class="pageNumber"></span> / <span class="totalPages"></span></span>
</div>"""

PRINT = r'''
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright
src, out, footer = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page()
    pg.goto(src.as_uri(), wait_until="networkidle")
    pg.evaluate("document.fonts.ready")
    out.write_bytes(pg.pdf(format="A4", print_background=True, prefer_css_page_size=True,
                           display_header_footer=True, header_template="<div></div>", footer_template=footer))
    b.close()
'''


def to_html(md):
    md = re.sub(r"(?m)^([^\n|>#-].*)\n(\|)", r"\1\n\n\2", md)    # 段落後直接接表格時補空行 (markdown 才認得表格)
    md = re.sub(r"(?m)^((?![ \t]*(?:[-*]|\d+\.)[ \t]).+)\n(?=(?:[-*]|\d+\.)[ \t])", r"\1\n\n", md)  # 段落後直接接清單也補空行
    return markdown.markdown(md, extensions=["tables", "sane_lists", "fenced_code"])


def main():
    asm = ASM.read_text(encoding="utf-8").replace("](img/", "](扭簧裝配/img/")
    body = to_html(SRC.read_text(encoding="utf-8")) + '<div class="appendix">' + to_html(asm) + "</div>"
    HTML.write_text(f'<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8">'
                    f'<title>站高與膝彈簧方案</title><style>{CSS}</style></head><body>{body}</body></html>',
                    encoding="utf-8")
    subprocess.run([PLAYWRIGHT_PY, "-c", PRINT, str(HTML), str(PDF), FOOTER], check=True)
    print("PDF ->", PDF.name, f"{PDF.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
