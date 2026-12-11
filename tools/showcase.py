"""GitHub 首頁展示: 原地跳逐級加高每個階段的影片 (GIF 直接在 README 播, 點進去看 mp4) + 評估數據, 持續更新。

    python tools/showcase.py                 # 產生一次 (docs/showcase/ + README 標記區), 不推
    python tools/showcase.py --push          # 產生 + 只 commit 展示檔與 README + push origin main
    python tools/showcase.py --watch         # 每 5 分鐘檢查, 有新影片 / 新評估就更新並推; 串接結束後再推最後一次就退出

只提交 docs/showcase/、README.md 的 SHOWCASE 區塊、評估報告 (runs/capacity) 與「練完且評估過」的階段模型; 其他未提交的改動不會被帶進 commit。
"""
import argparse
import datetime
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RL = os.path.join(ROOT, "sim", "rl")
OUT = os.path.join(ROOT, "docs", "showcase")
README = os.path.join(ROOT, "README.md")
START, END = "<!-- SHOWCASE:START -->", "<!-- SHOWCASE:END -->"
LOG = os.path.join(ROOT, "tools", "logs", "showcase.log")
sys.path.insert(0, RL)


def log(*a):
    msg = f"[{datetime.datetime.now():%m-%d %H:%M}] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def stages():
    import jump_stages as js
    return js


def stage_state(js, k):
    """→ dict(video, label, steps, jumps, final, summary) 或 None (還沒開始)"""
    s = js.STAGES[k]
    run = os.path.join(RL, "runs", s["name"])
    idx = os.path.join(run, "videos", "index.json")
    if not os.path.exists(idx):
        return None
    try:
        rows = [r for r in json.load(open(idx, encoding="utf-8")) if os.path.exists(os.path.join(run, "videos", r["file"]))]
    except (ValueError, OSError):
        return None
    if not rows:
        return None
    r = rows[-1]                                                # zz_final 排最後; 訓練中 = 最新 checkpoint
    st = dict(video=os.path.join(run, "videos", r["file"]), final=r["file"] == "zz_final.mp4",
              steps=r.get("steps"), jumps=r.get("jumps", []), row=r, summary=None)
    if os.path.exists(os.path.join(RL, "runs", "capacity", s["name"] + ".json")):
        try:
            st["summary"] = js.check(k)[1]
        except Exception as e:                                  # noqa: BLE001  (評估檔還在寫)
            log("評估檔讀取略過", k, e)
    return st


def media(src, name):
    """mp4 → docs/showcase/<name>.mp4 (H.264 壓縮) + .gif (README 內播放)"""
    os.makedirs(OUT, exist_ok=True)
    mp4, gif = os.path.join(OUT, name + ".mp4"), os.path.join(OUT, name + ".gif")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-c:v", "libx264", "-crf", "28", "-preset", "slow",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", mp4], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vf",
                    "fps=10,scale=480:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];"
                    "[b][p]paletteuse=dither=bayer:bayer_scale=4", gif], check=True)
    return os.path.relpath(mp4, ROOT).replace("\\", "/"), os.path.relpath(gif, ROOT).replace("\\", "/")


def build():
    js = stages()
    cells, rows, best = [], [], None
    meta_p = os.path.join(OUT, "meta.json")
    meta = json.load(open(meta_p, encoding="utf-8")) if os.path.exists(meta_p) else {}
    for k in sorted(js.STAGES):
        s = js.STAGES[k]
        st = stage_state(js, k)
        if st is None:
            rows.append(f"| {k} cm | {s['cap']} N·m | {s.get('brg', 'HK1012')} | 尚未開始 | | | | | |")
            continue
        name = s["name"]
        sig = hashlib.md5(open(st["video"], "rb").read()).hexdigest()
        if meta.get(name) != sig or not os.path.exists(os.path.join(OUT, name + ".gif")):
            media(st["video"], name)
            meta[name] = sig
            log("影片更新", name, os.path.basename(st["video"]))
        mp4, gif = f"docs/showcase/{name}.mp4", f"docs/showcase/{name}.gif"
        jumps = ", ".join(f"{a:g}→{b:.1f}" for a, b in st["jumps"])
        sm = st["summary"]
        if sm:
            verdict = ("✗ 過載: " + "、".join(sm["over"])) if sm["over"] else ("△ " + "、".join(sm["warn"]) if sm.get("warn") else "✓ 未過載")
            ap_ = ", ".join(f"{h*100:.0f}→{c*100:.1f}" for h, c in sm["apex"])
            rows.append(f"| {k} cm | {s['cap']} N·m | {sm.get('brg', 'HK1012')} | {ap_} | **{sm['apex_top']*100:.1f}** | "
                        f"{sm['fn20']:.0f} N | {sm['coupler']:.0f} N | {sm['i_leg']:.0f} A | {verdict} |")
            if not sm["over"] and (best is None or sm["apex_top"] > best[0]):
                best = (sm["apex_top"], k, s["cap"])
            tag = "完成"
        else:
            lab = st["row"].get("label", "")
            tag = (f"訓練中 ({lab})" if lab else "訓練中") if not st["final"] else "評估中"
            rows.append(f"| {k} cm | {s['cap']} N·m | {s.get('brg', 'HK1012')} | 影片: {jumps} | | | | | {tag} |")
        cells.append((k, tag, jumps, gif, mp4))
    json.dump(meta, open(meta_p, "w", encoding="utf-8"), indent=1)

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    md = [START, "", "## 最新進度: 原地跳逐級加高 (自動更新)", "",
          f"> 最後更新 {now} · 每個階段練完自動評估, 過載 (每輪 20 ms > 1000 N / 連桿 > 3400 N / 撞限位 / 跌倒) 就停 · "
          "腿扭力硬上限 = 實機驅動器扭力限制 · 15 cm 起連桿軸承 GE 10 C", ""]
    if best:
        md += [f"**目前不過載的最高: 原地跳 {best[0]*100:.1f} cm** (階段 {best[1]} cm, 腿扭力上限 {best[2]} N·m)", ""]
    # GIF 一排最多 3 個
    for i in range(0, len(cells), 3):
        grp = cells[i:i + 3]
        md.append("| " + " | ".join(f"{k} cm 階段 — {tag}" for k, tag, *_ in grp) + " |")
        md.append("|" + "---|" * len(grp))
        md.append("| " + " | ".join(f"[![{k}cm]({gif})]({mp4})<br>目標→頂點 cm: {j}" for k, _, j, gif, mp4 in grp) + " |")
        md.append("")
    md += ["| 階段 | 腿扭力上限 | 連桿軸承 | 各目標 → 實際頂點 (cm) | 最高 | 落地單輪力 20 ms | 連桿力 | 每腿電流 | 判定 |",
           "|---|---|---|---|---|---|---|---|---|", *rows, "",
           "GIF 點下去是高畫質 mp4。詳細: [承受能力評估](sim/rl/runs/capacity/承受能力評估.md) · "
           "產生程式: [tools/showcase.py](tools/showcase.py)", "", END]
    block = "\n".join(md)
    txt = open(README, encoding="utf-8").read()
    if START in txt and END in txt:
        txt = txt[:txt.index(START)] + block + txt[txt.index(END) + len(END):]
    else:                                                      # 第一次: 放在第一個 '---' 之前 (規格表下面)
        i = txt.index("\n---\n")
        txt = txt[:i] + "\n\n" + block + "\n" + txt[i:]
    open(README, "w", encoding="utf-8", newline="\n").write(txt)


def git(*a, check=True):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=check)


def push():
    paths = ["README.md", "docs/showcase", "tools/showcase.py"]
    paths += [os.path.relpath(p, ROOT).replace("\\", "/") for p in            # 評估報告 (承受能力 / 各階段 / 總表)
              glob.glob(os.path.join(RL, "runs", "capacity", "*.md")) + glob.glob(os.path.join(RL, "runs", "capacity", "*.json"))]
    for r in glob.glob(os.path.join(RL, "runs", "exp_jump_*cm")):              # 練完且評估過的階段: 模型 + 設定 + 曲線
        if os.path.exists(os.path.join(RL, "runs", "capacity", os.path.basename(r) + ".json")):
            paths += [os.path.relpath(os.path.join(r, n), ROOT).replace("\\", "/") for n in
                      ("model_last.zip", "vecnorm.pkl", "env_cfg.json", "progress.csv") if os.path.exists(os.path.join(r, n))]
    git("add", "--", *paths)
    if not git("diff", "--cached", "--quiet", "--", *paths, check=False).returncode:
        log("沒有變更, 不推")
        return
    msg = f"展示更新: 原地跳逐級加高 ({datetime.datetime.now():%m-%d %H:%M})\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
    git("commit", "-m", msg, "--", *paths)
    r = git("push", "origin", "HEAD:main", check=False)
    if r.returncode:
        git("pull", "--rebase", "--autostash", "origin", "main", check=False)
        r = git("push", "origin", "HEAD:main", check=False)
    log("推送", "OK" if r.returncode == 0 else ("失敗: " + r.stderr.strip()[-300:]))


def chain_done():
    p = os.path.join(RL, "runs", "jump_chain.log")
    if not os.path.exists(p):
        return False
    t = open(p, encoding="utf-8", errors="ignore").read()[-3000:]
    if os.path.exists(os.path.join(RL, "runs", "chain_pending")):      # 還有排隊 / 進行中的串接 (jump_stages --after-log)
        return False
    return ("全部階段完成" in t) or ("→ 停止" in t) or ("失敗:" in t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--interval", type=int, default=300)
    ap.add_argument("--max-hours", type=float, default=24)
    a = ap.parse_args()
    if not a.watch:
        build()
        if a.push:
            push()
        return
    t0, last = time.time(), None
    log("開始監看", f"每 {a.interval} s")
    while time.time() - t0 < a.max_hours * 3600:
        done = chain_done()
        try:
            js = stages()
            sig = []
            for k in sorted(js.STAGES):
                n = js.STAGES[k]["name"]
                sig += [f for f in glob.glob(os.path.join(RL, "runs", n, "videos", "*.mp4")) if ".tmp" not in f]
                sig += glob.glob(os.path.join(RL, "runs", "capacity", n + ".json"))
            sig = sorted((f, os.path.getmtime(f)) for f in sig)
            if sig != last:
                time.sleep(20)                                   # 等檔案寫完
                build()
                push()
                last = sig
        except Exception as e:                                   # noqa: BLE001
            log("錯誤 (下輪再試):", repr(e))
        if done:
            log("串接已結束, 最後一次更新完成, 退出")
            return
        time.sleep(a.interval)
    log("超過時限, 退出")


if __name__ == "__main__":
    main()
