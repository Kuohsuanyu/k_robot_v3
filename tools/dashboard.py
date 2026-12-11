"""雙足輪式 v1 訓練控制台 (tkinter)。雙擊 tools/控制台.bat 開啟。

功能
  - 每個訓練階段一張卡片: 模仿學習 (DAgger) 進度條、PPO 進度條、跌倒率曲線、跳躍誤差、輪力、預計完成時間
  - 「我不在電腦前」: 開啟後 Claude Code 在這個專案做常規工作不必等你按確認 (tools/away_mode.py)
  - 「訓練結束自動接下一階段」: 勾選後, 沒有訓練在跑時自動啟動 retrain_all.py --run (不需要 Claude)
  - 「接著訓練」: 手動啟動 retrain_all.py --run (硬體變更後的總管線, sim/rl/docs/06)
  - 「完善架構」: 另開一個 Claude Code (headless) 依說明文件盡可能完善架構 → 測試 → 產生 PDF → commit (不 push)
  - 「產生說明 PDF」: tools/build_docs_pdf.py
每 20 秒自動更新。關掉視窗不影響正在跑的訓練。
"""
import csv
import datetime
import glob
import json
import os
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

import psutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RL = os.path.join(ROOT, "sim", "rl")
RUNS = os.path.join(RL, "runs")
TOOLS = os.path.join(ROOT, "tools")
LOGS = os.path.join(TOOLS, "logs")
STATE = os.path.join(TOOLS, ".dashboard.json")
PY = sys.executable
sys.path.insert(0, RL)
sys.path.insert(0, TOOLS)
import away_mode  # noqa: E402
import pipeline  # noqa: E402  (進度卡片仍列舊版階段)
import retrain_all  # noqa: E402  (接著訓練 / 自動接續用新版總管線)

REFRESH_MS = 20_000
NO_NEW = subprocess.CREATE_NEW_CONSOLE if os.name == "nt" else 0
FONT = ("Microsoft JhengHei", 10)
FONT_B = ("Microsoft JhengHei", 11, "bold")
FONT_S = ("Microsoft JhengHei", 9)


# ------------------------------------------------------------------ 讀取狀態
def _arg(cmd, key, default=None):
    return cmd[cmd.index(key) + 1] if key in cmd else default


def stage_specs():
    """[(名稱, 說明, BC 輪數 或 None, PPO 目標步數)]; 加上管線外的 rl_v1_walk 與其他 runs/ 資料夾"""
    out = [("rl_v1_walk", "速度追蹤 + 自平衡 (正式版本)", None, 6e6)]
    for name, desc, cmds in pipeline.STAGES:
        iters, steps = None, None
        for c in cmds:
            if c[0] == "bc_pretrain.py":
                iters = int(_arg(c, "--iters", 8))
            if c[0] == "train.py":
                steps = float(_arg(c, "--steps", 3e7))
        out.append((name, desc, iters, steps))
    known = {s[0] for s in out}
    for d in sorted(glob.glob(os.path.join(RUNS, "*"))):
        n = os.path.basename(d)
        if os.path.isdir(d) and n not in known and n not in ("bench", "terrain_eval", "_archive") \
                and os.path.exists(os.path.join(d, "progress.csv")):
            out.append((n, "實驗", None, None))
    return out


def read_progress(name):
    p = os.path.join(RUNS, name, "progress.csv")
    if not os.path.exists(p):
        return []
    rows, header = [], None
    with open(p, encoding="utf-8", errors="ignore") as f:
        for r in csv.reader(f):
            if not r:
                continue
            if r[0] == "steps":
                header = r
                continue
            if header:
                d = {}
                for k, v in zip(header, r):
                    try:
                        d[k] = float(v)
                    except ValueError:
                        pass
                rows.append(d)
    return rows


def read_bc(name):
    p = os.path.join(RUNS, name, "train.log")
    if not os.path.exists(p):
        return 0, None
    n, last = 0, None
    with open(p, encoding="utf-8", errors="ignore") as f:
        for ln in f:
            if ln.startswith("DAgger "):
                n += 1
                last = ln.strip()
    return n, last


JOB_INFO = {}   # run 名稱 -> (pid, 目標步數 或 None); running_jobs() 順便更新


def running_jobs():
    """正在跑的 python 腳本: {run 名稱: 腳本} 以及其他工作清單"""
    jobs, other = {}, []
    JOB_INFO.clear()
    for p in psutil.process_iter(["name", "cmdline"]):
        try:
            cl = p.info["cmdline"] or []
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if not cl or "python" not in (p.info["name"] or "").lower():
            continue
        s = " ".join(cl)
        for script in ("train.py", "bc_pretrain.py"):
            if script in s and "--name" in cl and "multiprocessing" not in s:
                name = cl[cl.index("--name") + 1]
                jobs[name] = script
                if script == "train.py":
                    st = float(_arg(cl, "--steps", 30e6))
                else:                                   # BC: 輪數 >= 3 才算正式訓練
                    st = None if int(_arg(cl, "--iters", 6)) >= 3 else 0
                JOB_INFO[name] = (p.pid, st)
        for script in ("retrain_all.py", "jump_stages.py", "pipeline.py", "bench.py", "terrain_eval.py", "record.py", "evaluate.py"):
            if script in s and script not in other and "multiprocessing" not in s:
                other.append(script)
    return jobs, other


def load_state():
    try:
        return json.load(open(STATE, encoding="utf-8"))
    except Exception:
        return {}


def save_state(d):
    with open(STATE, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)


def find_claude():
    cands = sorted(glob.glob(os.path.expanduser(
        "~/.vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude.exe")), key=os.path.getmtime)
    if cands:
        return cands[-1]
    from shutil import which
    return which("claude")


IMPROVE_PROMPT = """你在「雙足輪式 v1」專案 (工作目錄是專案根目錄, RL 程式在 sim/rl)。使用者不在電腦前, 請自主工作並全部用繁體中文。

目標: 盡可能完善 RL 架構、程式品質與說明文件, 最後產生說明 PDF。

先做:
1. 讀 sim/rl/README.md、sim/rl/docs/01–05、tools/ 下的工具, 了解目前狀態與「還沒做」清單 (docs/04 第 5 節、docs/05 第 5 節)。
2. 用 PowerShell Get-Process / 看 sim/rl/runs/*/train.log 最後修改時間, 確認哪些訓練正在跑。

規則 (一定要遵守):
- 絕對不要停止、重啟或干擾正在跑的訓練; 不要開新的長時間訓練 (超過 10 分鐘的都不要)。
- 改程式後用小規模測試驗證 (例如 train.py ... --steps 2e4 --envs 4 --workers 2 --name exp_smoke_xxx, 測完刪掉該資料夾)。
- 遵守 sim/rl/docs/05 的設計負載 (輪力 500/1000 N)、馬達峰值 80% / 平常額定內、版本命名規則 (rl_vN_貢獻 / exp_*)。
- 不要 git push, 不要刪除使用者的檔案, 不要動到專案外的檔案, 不要安裝套件。
- 改動要能讓正在跑的訓練接下來的階段 (pipeline.py) 直接用, 不能破壞相容性 (env_cfg.json、觀測維度、RLCtrl)。

做完:
- 更新 sim/rl/docs/ 與 README 對應段落。
- 執行 python tools/build_docs_pdf.py 產生 PDF。
- git add 你改的檔案並 commit (訊息用繁體中文, 結尾加 Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>)。
- 把做了什麼、測試結果、還沒做的寫進 tools/logs/improve_report_<日期時間>.md。
"""


# ------------------------------------------------------------------ 介面
class Card(ttk.Frame):
    def __init__(self, master, name, desc, iters, steps):
        super().__init__(master, padding=8, relief="groove", borderwidth=1)
        self.name, self.iters, self.steps = name, iters, steps
        top = ttk.Frame(self)
        top.pack(fill="x")
        lbl = ttk.Label(top, text=name, font=FONT_B, cursor="hand2")
        lbl.pack(side="left")
        lbl.bind("<Double-Button-1>", lambda e: self.open_log())
        ttk.Label(top, text="  " + desc, font=FONT_S, foreground="#555").pack(side="left")
        self.status = ttk.Label(top, text="", font=FONT_B)
        self.status.pack(side="right")
        body = ttk.Frame(self)
        body.pack(fill="x", pady=(4, 0))
        left = ttk.Frame(body)
        left.pack(side="left", fill="x", expand=True)
        self.bc_bar = self.bc_txt = None
        if iters:
            r = ttk.Frame(left)
            r.pack(fill="x", pady=1)
            ttk.Label(r, text="模仿學習", width=9, font=FONT_S).pack(side="left")
            self.bc_bar = ttk.Progressbar(r, maximum=iters, length=320)
            self.bc_bar.pack(side="left", fill="x", expand=True)
            self.bc_txt = ttk.Label(r, text="", width=26, font=FONT_S)
            self.bc_txt.pack(side="left", padx=6)
        r = ttk.Frame(left)
        r.pack(fill="x", pady=1)
        ttk.Label(r, text="PPO", width=9, font=FONT_S).pack(side="left")
        self.ppo_bar = ttk.Progressbar(r, maximum=1000, length=320)
        self.ppo_bar.pack(side="left", fill="x", expand=True)
        self.ppo_txt = ttk.Label(r, text="", width=26, font=FONT_S)
        self.ppo_txt.pack(side="left", padx=6)
        self.metrics = ttk.Label(left, text="", font=FONT_S, foreground="#333")
        self.metrics.pack(anchor="w", pady=(3, 0))
        self.canvas = tk.Canvas(body, width=220, height=62, bg="white", highlightthickness=1,
                                highlightbackground="#ccc")
        self.canvas.pack(side="right", padx=(8, 0))

    def open_log(self):
        p = os.path.join(RUNS, self.name, "train.log")
        if os.path.exists(p):
            os.startfile(p)

    def spark(self, ys, color, lo=0.0, hi=1.0):
        c = self.canvas
        if len(ys) < 2:
            return
        W, H = 220, 62
        ys = ys[-120:]
        pts = []
        for i, y in enumerate(ys):
            x = 4 + (W - 8) * i / (len(ys) - 1)
            yy = H - 4 - (H - 8) * (min(max(y, lo), hi) - lo) / (hi - lo + 1e-9)
            pts += [x, yy]
        c.create_line(*pts, fill=color, width=2)

    def update_card(self, running):
        rows = read_progress(self.name)
        bc_n, bc_last = read_bc(self.name) if self.iters else (0, None)
        done = pipeline.done(self.name) if self.name in [s[0] for s in pipeline.STAGES] else \
            os.path.exists(os.path.join(RUNS, self.name, "model_last.zip"))
        # 狀態
        if running:
            st, col = ("模仿學習中" if running == "bc_pretrain.py" else "PPO 訓練中"), "#1a7f37"
        elif done:
            st, col = "✔ 完成", "#2b5797"
        elif rows or bc_n:
            st, col = "停止 (未完成)", "#b35900"
        else:
            st, col = "等待中", "#777"
        self.status.config(text=st, foreground=col)
        # 模仿學習
        if self.bc_bar is not None:
            self.bc_bar["value"] = bc_n
            fell = ""
            if bc_last and "跌倒" in bc_last:
                fell = "  跌倒 " + bc_last.split("跌倒")[1].split()[0]
            self.bc_txt.config(text=f"{bc_n}/{self.iters} 輪{fell}")
        # PPO
        steps = rows[-1]["steps"] if rows else 0
        tgt = self.steps or max(steps, 1)
        frac = min(steps / tgt, 1.0) if tgt else 0
        if done:
            frac = 1.0
        self.ppo_bar["value"] = 1000 * frac
        eta = ""
        if running == "train.py" and len(rows) >= 5:
            r0, r1 = rows[max(0, len(rows) - 30)], rows[-1]
            dm = r1.get("minutes", 0) - r0.get("minutes", 0)
            if dm > 0:
                rate = (r1["steps"] - r0["steps"]) / dm
                left = max(tgt - steps, 0) / max(rate, 1)
                eta = "  完成約 " + (datetime.datetime.now() + datetime.timedelta(minutes=left)).strftime("%H:%M")
        self.ppo_txt.config(text=f"{steps / 1e6:.1f}M / {tgt / 1e6:.0f}M ({100 * frac:.0f}%)" + eta)
        # 指標
        m = []
        if rows:
            last = rows[-10:]
            avg = lambda k: sum(r.get(k, 0) for r in last) / len(last)  # noqa: E731
            m.append(f"跌倒率 {avg('fall_rate'):.2f}")
            m.append(f"速度追蹤 {avg('r_track_vx'):.2f}/2")
            if any("jump_err_cm" in r for r in last):
                je = [r["jump_err_cm"] for r in last if "jump_err_cm" in r and r["jump_err_cm"] == r["jump_err_cm"]]
                if je:
                    m.append(f"跳躍誤差 {sum(je) / len(je):.1f} cm")
            if any("wheel_fn_p95" in r for r in last):
                m.append(f"輪力 p95 {avg('wheel_fn_p95'):.0f} N 過載 {avg('wheel_over_rate'):.2f}")
            if any("terrain_level" in r for r in last):
                m.append(f"地形等級 {avg('terrain_level'):.2f}/5")
            m.append(f"腿電流 {avg('i_leg_mean'):.1f} A")
        self.metrics.config(text="   ".join(m) if m else "—")
        # 曲線: 跌倒率 (紅), 跳躍誤差/10cm (藍)
        self.canvas.delete("all")
        self.canvas.create_text(6, 6, text="跌倒率", anchor="nw", fill="#c0392b", font=("Microsoft JhengHei", 7))
        self.spark([r.get("fall_rate", 0) for r in rows], "#c0392b")
        je = [min(r["jump_err_cm"] / 10, 1) for r in rows if "jump_err_cm" in r and r["jump_err_cm"] == r["jump_err_cm"]]
        if je:
            self.canvas.create_text(50, 6, text="跳躍誤差", anchor="nw", fill="#2b5797", font=("Microsoft JhengHei", 7))
            self.spark(je, "#2b5797")


class App(tk.Tk):
    def __init__(self):
        if os.name == "nt":
            try:                                                   # 高解析度螢幕字不糊、座標一致
                import ctypes
                ctypes.windll.shcore.SetProcessDpiAwareness(1)
            except Exception:
                pass
        super().__init__()
        self.title("雙足輪式 v1 訓練控制台")
        self.geometry("1180x820")
        st = ttk.Style(self)
        st.configure("TButton", font=FONT)
        st.configure("Away.TButton", font=FONT_B, foreground="#b30000")
        self.state_ = load_state()
        bar = ttk.Frame(self, padding=8)
        bar.pack(fill="x")
        self.away_btn = ttk.Button(bar, command=self.toggle_away, width=22)
        self.away_btn.pack(side="left")
        self.auto_var = tk.BooleanVar(value=self.state_.get("auto_next", False))
        ttk.Checkbutton(bar, text="訓練結束自動接下一階段", variable=self.auto_var,
                        command=self.save_auto).pack(side="left", padx=10)
        self.auto_away_var = tk.BooleanVar(value=away_mode.load_cfg()["auto_away_on_train"])
        ttk.Checkbutton(bar, text="開始訓練時自動開「我不在電腦前」", variable=self.auto_away_var,
                        command=self.save_auto_away).pack(side="left", padx=(0, 10))
        self.judged = set()                                 # 已判斷過的訓練行程 (手動關掉後不會再被同一個訓練打開)
        ttk.Button(bar, text="接著訓練", command=self.start_pipeline).pack(side="left", padx=3)
        ttk.Button(bar, text="完善架構", command=self.improve).pack(side="left", padx=3)
        ttk.Button(bar, text="產生說明 PDF", command=self.build_pdf).pack(side="left", padx=3)
        ttk.Button(bar, text="開啟 runs", command=lambda: os.startfile(RUNS)).pack(side="left", padx=3)
        ttk.Button(bar, text="更新", command=self.refresh).pack(side="right")
        self.info = ttk.Label(self, text="", font=FONT_S, foreground="#555", padding=(10, 0))
        self.info.pack(fill="x")
        # 卡片區 (可捲動)
        outer = ttk.Frame(self)
        outer.pack(fill="both", expand=True, padx=8, pady=6)
        cv = tk.Canvas(outer, highlightthickness=0)
        sb = ttk.Scrollbar(outer, orient="vertical", command=cv.yview)
        self.inner = ttk.Frame(cv)
        self.inner.bind("<Configure>", lambda e: cv.configure(scrollregion=cv.bbox("all")))
        win = cv.create_window((0, 0), window=self.inner, anchor="nw")
        cv.bind("<Configure>", lambda e: cv.itemconfigure(win, width=e.width))
        cv.configure(yscrollcommand=sb.set)
        cv.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        cv.bind_all("<MouseWheel>", lambda e: cv.yview_scroll(-e.delta // 120, "units"))
        self.cards = {}
        self.log = tk.Text(self, height=6, font=FONT_S, bg="#f7f7f7")
        self.log.pack(fill="x", padx=8, pady=(0, 8))
        self.refresh()

    # ---------------------------------------------------------- 動作
    def say(self, msg):
        self.log.insert("end", time.strftime("%H:%M:%S  ") + msg + "\n")
        self.log.see("end")

    def toggle_away(self):
        if away_mode.is_on():
            self.say(away_mode.turn_off())
        else:
            if not messagebox.askyesno("我不在電腦前", "開啟後, Claude Code 在這個專案裡跑腳本、編輯 sim/ docs/ tools/、"
                                       "git commit / push (不含 force) 都不再詢問。\n\n"
                                       "其他動作 (刪資料夾、安裝套件、專案外檔案) 仍會詢問; force push / reset --hard 一律禁止。\n\n"
                                       "第一次開啟後若沒生效: 在 Claude Code 輸入 /hooks 開一次再關掉, 或重開對話。\n\n確定開啟?"):
                return
            self.say(away_mode.turn_on())
        self.update_away()

    def update_away(self):
        on = away_mode.is_on()
        auto = away_mode.auto_info()
        self.away_btn.config(text=("● 我不在電腦前: 開啟中" + (" (自動)" if auto else "")) if on else "○ 我不在電腦前: 關閉",
                             style="Away.TButton" if on else "TButton")

    def save_auto_away(self):
        v = bool(self.auto_away_var.get())
        away_mode.set_cfg(auto_away_on_train=v)
        self.say("開始訓練時自動開「我不在電腦前」: " + ("開啟" if v else "關閉") + " (寫入 tools/settings.json)")

    def save_auto(self):
        self.state_["auto_next"] = bool(self.auto_var.get())
        save_state(self.state_)
        self.say("自動接續 " + ("開啟" if self.auto_var.get() else "關閉"))

    def _launch_pipeline(self):
        os.makedirs(LOGS, exist_ok=True)
        log = os.path.join(LOGS, time.strftime("retrain_%m%d_%H%M.log"))
        f = open(log, "w", encoding="utf-8")
        subprocess.Popen([PY, "retrain_all.py", "--run"], cwd=RL, stdout=f, stderr=subprocess.STDOUT,
                         env=dict(os.environ, PYTHONIOENCODING="utf-8"), creationflags=subprocess.CREATE_NO_WINDOW)
        self.say(f"已啟動 retrain_all.py --run (log: {os.path.relpath(log, ROOT)})")

    def start_pipeline(self):
        jobs, other = running_jobs()
        if jobs or {"pipeline.py", "retrain_all.py", "jump_stages.py"} & set(other):
            messagebox.showinfo("接著訓練", "已經有訓練在跑: " + ", ".join(list(jobs) + other))
            return
        nxt = retrain_all.next_step()
        if nxt is None:
            messagebox.showinfo("接著訓練", "所有階段都已完成")
            return
        if messagebox.askyesno("接著訓練", f"從 {nxt} 開始依序訓練 (每階段完會自動評估)?"):
            self._launch_pipeline()

    def improve(self):
        exe = find_claude()
        if not exe:
            messagebox.showerror("完善架構", "找不到 claude.exe (VS Code Claude Code 擴充套件)")
            return
        if not messagebox.askyesno("完善架構", "會另開一個 Claude Code (不需要你操作), 依說明文件的待辦盡可能完善架構:\n"
                                   "讀文件 → 改程式 → 小規模測試 → 更新文件 → 產生 PDF → commit (不 push)。\n\n"
                                   "不會停止正在跑的訓練。會用到你的 Claude 用量, 可能跑數十分鐘。\n"
                                   "如果這個對話也正在改同樣的檔案, 兩邊可能互相覆蓋, 建議其中一邊做就好。\n\n確定開始?"):
            return
        os.makedirs(LOGS, exist_ok=True)
        log = os.path.join(LOGS, time.strftime("claude_improve_%m%d_%H%M.log"))
        allow = list(dict.fromkeys(away_mode._COMMON_ALLOW + away_mode._EDIT))
        cmd = [exe, "-p", IMPROVE_PROMPT, "--permission-mode", "acceptEdits", "--allowedTools", *allow]
        f = open(log, "w", encoding="utf-8")
        subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        self.say(f"已啟動「完善架構」(log: {os.path.relpath(log, ROOT)}; 完成後報告在 tools/logs/improve_report_*.md)")

    def build_pdf(self):
        self.say("產生說明 PDF 中…")

        def work():
            r = subprocess.run([PY, os.path.join(TOOLS, "build_docs_pdf.py")], capture_output=True, text=True,
                               encoding="utf-8", errors="ignore", env=dict(os.environ, PYTHONIOENCODING="utf-8"),
                               creationflags=subprocess.CREATE_NO_WINDOW)
            out = (r.stdout + r.stderr).strip().splitlines()
            self.after(0, lambda: self.say(out[-1] if out else "完成"))
            if r.returncode == 0:
                os.startfile(os.path.join(ROOT, "docs", "report"))
        threading.Thread(target=work, daemon=True).start()

    # ---------------------------------------------------------- 更新
    def refresh(self):
        try:
            jobs, other = running_jobs()
            specs = stage_specs()
            for name, desc, iters, steps in specs:
                if name not in self.cards:
                    c = Card(self.inner, name, desc, iters, steps)
                    c.pack(fill="x", pady=4)
                    self.cards[name] = c
                self.cards[name].update_card(jobs.get(name))
            # 自動判斷: 偵測到正式訓練在跑 (包括不是從這裡啟動的) → 開「我不在電腦前」; 每個訓練行程只判斷一次
            for name, (pid, st) in JOB_INFO.items():
                if pid not in self.judged:
                    self.judged.add(pid)
                    msg = away_mode.auto_on_train(f"偵測到 {name} 正在訓練", st)
                    if msg:
                        self.say(msg)
            self.update_away()
            busy = list(jobs) + other
            self.info.config(text=f"更新 {time.strftime('%H:%M:%S')}   執行中: {', '.join(busy) if busy else '無'}   "
                                  f"(雙擊階段名稱開 log)")
            # 自動接續
            if self.auto_var.get() and not jobs and not {"pipeline.py", "retrain_all.py", "jump_stages.py"} & set(other):
                nxt = retrain_all.next_step()
                tried = self.state_.setdefault("auto_tried", {})
                if nxt and time.time() - tried.get(nxt, 0) > 6 * 3600:      # 同一階段 6 小時內只自動啟動一次 (避免失敗無限重試)
                    tried[nxt] = time.time()
                    save_state(self.state_)
                    self.say(f"自動接續: 沒有訓練在跑, 啟動 {nxt}")
                    self._launch_pipeline()
        except Exception as e:                                   # 讀到寫一半的檔案之類, 下次再試
            self.info.config(text=f"更新失敗: {e}")
        self.after(REFRESH_MS, self.refresh)


if __name__ == "__main__":
    App().mainloop()
