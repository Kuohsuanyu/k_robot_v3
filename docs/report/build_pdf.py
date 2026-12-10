"""report.html → 雙足輪式v1_設計說明書.pdf (Playwright / Chromium + pypdf)。

用法 (cadskills 環境):  python build_pdf.py
頁尾 (頁碼) 由 Chromium 產生; 封面頁改用「無頁尾」版本替換, 所以封面沒有頁碼。
"""
import io
from pathlib import Path

from playwright.sync_api import sync_playwright
from pypdf import PdfReader, PdfWriter

HERE = Path(__file__).resolve().parent
SRC = HERE / "report.html"
OUT = HERE / "雙足輪式v1_設計說明書.pdf"

FOOTER = """
<div style="width:100%; font-family:'Noto Sans TC','Microsoft JhengHei',sans-serif; font-size:7pt; color:#8a9097;
            padding:0 16mm; display:flex; justify-content:space-between;">
  <span>雙足輪式機器人 v1 · 設計說明書</span>
  <span><span class="pageNumber"></span> / <span class="totalPages"></span></span>
</div>"""

with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page()
    pg.goto(SRC.as_uri(), wait_until="networkidle")
    pg.evaluate("document.fonts.ready")
    common = dict(format="A4", print_background=True, prefer_css_page_size=True)
    body = pg.pdf(display_header_footer=True, header_template="<div></div>", footer_template=FOOTER, **common)
    plain = pg.pdf(**common)
    b.close()

rb, rp = PdfReader(io.BytesIO(body)), PdfReader(io.BytesIO(plain))
w = PdfWriter()
w.add_page(rp.pages[0])                 # 封面: 無頁尾
for pgobj in rb.pages[1:]:
    w.add_page(pgobj)
w.add_metadata({"/Title": "雙足輪式機器人 v1 設計說明書", "/Subject": "機構、停靠站架、電路規劃、模擬與控制"})
with open(OUT, "wb") as f:
    w.write(f)
print("PDF ->", OUT.name, len(rb.pages), "pages")
