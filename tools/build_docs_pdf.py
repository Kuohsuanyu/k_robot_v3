"""把 RL 說明文件 (sim/rl/README.md + sim/rl/docs/01–06) 合成一份 PDF。

    python tools/build_docs_pdf.py            # → docs/report/雙足輪式v1_RL說明文件.pdf
    python tools/build_docs_pdf.py --open     # 產生後直接打開

需要: mujoco_env 環境的 markdown 套件 + 系統內建的 Microsoft Edge (用 headless 列印成 PDF)。
文件內容一律以 Markdown 原檔為準, 這支程式只負責排版; 要改內容就改 .md 再重跑。
"""
import argparse
import datetime
import os
import re
import subprocess
import sys

import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RL = os.path.join(ROOT, "sim", "rl")
OUT = os.path.join(ROOT, "docs", "report", "雙足輪式v1_RL說明文件.pdf")
EDGE = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]

# (章節 id, 標題, 檔案)
SECTIONS = [
    ("overview", "總覽、版本與結果", os.path.join(RL, "README.md")),
    ("doc-01", "01 系統架構", os.path.join(RL, "docs", "01_系統架構.md")),
    ("doc-02", "02 訓練流程", os.path.join(RL, "docs", "02_訓練流程.md")),
    ("doc-03", "03 獎勵設計", os.path.join(RL, "docs", "03_獎勵設計.md")),
    ("doc-04", "04 開源參考與改進", os.path.join(RL, "docs", "04_開源參考與改進.md")),
    ("doc-05", "05 設計負載與安全限制", os.path.join(RL, "docs", "05_設計負載與安全限制.md")),
    ("doc-06", "06 硬體變更與重新訓練", os.path.join(RL, "docs", "06_硬體變更與重新訓練.md")),
]

CSS = """
@page { size: A4; margin: 16mm 14mm 16mm 14mm; }
body { font-family: "Microsoft JhengHei", "Noto Sans TC", sans-serif; font-size: 10pt; line-height: 1.55; color: #1d1d1f; }
h1 { font-size: 20pt; border-bottom: 2px solid #2b5797; padding-bottom: 4px; color: #1b3a6b; }
h2 { font-size: 14pt; color: #1b3a6b; margin-top: 18px; border-left: 4px solid #2b5797; padding-left: 8px; }
h3 { font-size: 11.5pt; color: #333; margin-top: 14px; }
section.doc { page-break-before: always; }
table { border-collapse: collapse; margin: 8px 0; width: 100%; font-size: 8.8pt; page-break-inside: auto; }
tr { page-break-inside: avoid; }
th, td { border: 1px solid #c8ccd2; padding: 3px 6px; vertical-align: top; }
th { background: #eef2f8; }
code { font-family: Consolas, monospace; font-size: 8.6pt; background: #f3f4f6; padding: 0 3px; border-radius: 3px; }
pre { background: #f6f8fa; border: 1px solid #e1e4e8; padding: 8px; font-size: 8pt; line-height: 1.35;
      white-space: pre-wrap; word-break: break-all; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
blockquote { border-left: 4px solid #d0d7de; margin: 8px 0; padding: 2px 10px; color: #555; background: #fafbfc; }
img { max-width: 100%; max-height: 120mm; display: block; margin: 6px auto; }
.cover { text-align: center; padding-top: 70mm; }
.cover h1 { border: none; font-size: 28pt; }
.cover .sub { font-size: 13pt; color: #555; }
.toc { margin: 20mm auto 0; width: 70%; text-align: left; font-size: 12pt; }
.toc a { color: #1b3a6b; text-decoration: none; }
.details { border: 1px dashed #c8ccd2; padding: 4px 10px; margin: 8px 0; }
a { color: #2b5797; }
"""


def md_to_html(path, sec_id):
    base = os.path.dirname(path)
    txt = open(path, encoding="utf-8").read()
    # <details> 在 PDF 裡展開顯示
    txt = re.sub(r"<details>\s*<summary>(.*?)</summary>", r'<div markdown="1" class="details">\n\n**\1**\n', txt, flags=re.S)
    txt = txt.replace("</details>", "</div>")
    # 文件之間的連結改成 PDF 內跳轉
    for sid, _, p in SECTIONS:
        name = os.path.basename(p)
        if name != "README.md":
            txt = re.sub(r"\]\((?:docs/)?" + re.escape(name) + r"(#[^)]*)?\)", f"](#{sid})", txt)
    txt = re.sub(r"\]\(\.\./README\.md(#[^)]*)?\)", "](#overview)", txt)
    html = markdown.markdown(txt, extensions=["tables", "fenced_code", "sane_lists", "md_in_html"])

    # 相對路徑圖片 → 絕對 file:///
    def fix(m):
        src = m.group(1)
        if re.match(r"^(https?:|file:|data:)", src):
            return m.group(0)
        ap = os.path.abspath(os.path.join(base, src)).replace("\\", "/")
        return f'src="file:///{ap}"' if os.path.exists(ap) else 'src=""'
    html = re.sub(r'src="([^"]+)"', fix, html)
    html = re.sub(r'<img[^>]*src=""[^>]*>', "", html)                     # 找不到的圖不放
    # 相對路徑的檔案連結 (影片、資料夾) 改成純文字, 避免 PDF 裡點了沒反應
    html = re.sub(r'<a href="(?!https?:|#)([^"]+)">(.*?)</a>', r"\2", html)
    return f'<section class="doc" id="{sec_id}">{html}</section>'


def build():
    today = datetime.date.today().isoformat()
    toc = "".join(f'<li><a href="#{sid}">{title}</a></li>' for sid, title, _ in SECTIONS)
    body = [f'<div class="cover"><h1>雙足輪式 v1　RL 策略說明文件</h1>'
            f'<div class="sub">架構、訓練流程、獎勵設計、開源參考、設計負載與結果</div>'
            f'<div class="sub">{today}</div><ol class="toc">{toc}</ol></div>']
    for sid, _, p in SECTIONS:
        if os.path.exists(p):
            body.append(md_to_html(p, sid))
    html = f'<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8"><title>RL 說明文件</title>' \
           f'<style>{CSS}</style></head><body>{"".join(body)}</body></html>'
    tmp = os.path.join(ROOT, "tools", "logs", "rl_docs.html")
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(html)
    edge = next((e for e in EDGE if os.path.exists(e)), None)
    if edge is None:
        sys.exit("找不到 Microsoft Edge, 改用瀏覽器打開 " + tmp + " 手動列印成 PDF")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    url = "file:///" + tmp.replace("\\", "/")
    subprocess.run([edge, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--run-all-compositor-stages-before-draw", "--virtual-time-budget=10000",
                    f"--print-to-pdf={OUT}", url], check=True, timeout=180,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return OUT


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--open", action="store_true")
    a = ap.parse_args()
    out = build()
    print("PDF ->", out, f"({os.path.getsize(out) / 1e6:.1f} MB)")
    if a.open:
        os.startfile(out)
