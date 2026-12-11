"""25 cm 原地跳 對照實驗: 架構優化 (軟體避震 + 過載自動調權重) 與 膝關節並聯彈簧 各自的效果。

三組都從 exp_jump_20cm 接續、同一個 25 cm 階段設定 (腿扭力上限 96 N·m、目標 3–25 cm、GE 10 C、6M 步):
  A  exp_jump_25cm     基準 (jump_stages 串接本來就會練)
  B  exp_vimp_25cm     + 軟體避震 (--vimp) + 過載自動調權重 (--lagrange)
  C  exp_kspring_25cm  B + 膝關節並聯扭簧 (--knee-spring, hw.KNEE_SPRING_DEFAULT)

    python ablation.py --run                 # 等 25 cm 串接結束 (runs/jump_chain_25.log) → 練 B、C → 評估 → 報表
    python ablation.py --run --no-wait       # 不等, 直接開始 (會跟串接搶 CPU)
    python ablation.py --report              # 只重新產生報表 runs/capacity/ablation_25cm.md

評估: capacity_eval.py 用各自的 model_best (沒有就 model_last; 基準只有 model_last), 高度 5 / 15 / 20 / 25 cm。
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np

import hw

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
LOG = os.path.join(RUNS, "ablation_25cm.log")
SRC = "runs/exp_jump_20cm/model_last.zip"
COMMON = ["--task", "jump", "--real", "--tq-cap", "96", "--h-range", "0.03", "0.25", "--bearing", "GE10C",
          "--resume", SRC, "--leg-std", "0.15", "--steps", "6e6", "--envs", "32", "--workers", "8"]
SPRING = [str(x) for x in hw.KNEE_SPRING_DEFAULT]
GROUPS = [
    ("A", "exp_jump_25cm", "基準", None),
    ("B", "exp_vimp_25cm", "軟體避震 + 過載自動調權重", ["--vimp", "--lagrange"]),
    ("C", "exp_kspring_25cm", f"B + 膝並聯扭簧 {SPRING[0]} N·m@站姿 / 零點 {SPRING[1]}° / +{SPRING[2]} kg",
     ["--vimp", "--lagrange", "--knee-spring", *SPRING]),
]
EVAL_H = ["0.05", "0.15", "0.20", "0.25"]


def log(msg):
    line = f"[{time.strftime('%m-%d %H:%M')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd):
    log("執行 " + " ".join(cmd))
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, "-u", *cmd], cwd=HERE, env=env,
                       stdout=open(LOG, "a", encoding="utf-8"), stderr=subprocess.STDOUT)
    if r.returncode:
        log(f"失敗 (exit {r.returncode})")
    return r.returncode == 0


def wait_chain():
    p = os.path.join(RUNS, "jump_chain_25.log")
    log(f"等 {p} 的 25 cm 串接結束 ...")
    while True:
        t = open(p, encoding="utf-8", errors="ignore").read()[-3000:] if os.path.exists(p) else ""
        if any(w in t for w in ("全部階段完成", "→ 停止", "失敗:", "不往上加")):
            log("串接已結束")
            return
        time.sleep(120)


def model_for(name):
    d = os.path.join(RUNS, name)
    for f in ("model_best.zip", "model_last.zip"):
        if os.path.exists(os.path.join(d, f)):
            return f"runs/{name}/{f}"
    return None


def train_stats(name, last=8):
    """訓練最後幾輪 rollout 的平均 (progress.csv)"""
    p = os.path.join(RUNS, name, "progress.csv")
    if not os.path.exists(p):
        return {}
    rows = list(csv.DictReader(open(p, encoding="utf-8")))[-last:]
    out = {}
    for k in ("fall_rate", "jump_err_cm", "wheel_fn_p95", "wheel_over_rate", "tau_leg_p95", "coupler_p95",
              "coupler_over_rate", "i_leg_mean", "lam_wheel", "lam_coupler"):
        v = [float(r[k]) for r in rows if r.get(k) not in (None, "")]
        if v:
            out[k] = float(np.mean(v))
    return out


def report():
    md = ["# 25 cm 原地跳 對照實驗 (架構優化 / 膝關節並聯彈簧)\n",
          f"三組都從 `{SRC}` 接續, 腿扭力上限 96 N·m、目標 3–25 cm、GE 10 C 連桿軸承 (注意線 "
          f"{hw.BEARINGS['GE10C']['warn']:.0f} N / 過載 {hw.BEARINGS['GE10C']['lim']:.0f} N)、單輪 20 ms 峰值上限 "
          f"{hw.WHEEL_FN_PEAK:.0f} N。\n",
          "| 組 | run | 內容 | 評估模型 |", "|---|---|---|---|"]
    evals = {}
    for g, name, txt, _ in GROUPS:
        cap = os.path.join(RUNS, "capacity", f"ablation_{name}.json")
        if not os.path.exists(cap):
            cap = os.path.join(RUNS, "capacity", f"{name}.json")      # 基準用串接本身的評估
        evals[g] = json.load(open(cap, encoding="utf-8")) if os.path.exists(cap) else None
        best = os.path.join(RUNS, name, "best.json")
        bt = ""
        if os.path.exists(best):
            b = json.load(open(best, encoding="utf-8"))
            bt = f" (best @ {b['steps'] / 1e6:.1f}M, {'合格' if b['feasible'] else '未合格'})"
        md.append(f"| {g} | `{name}` | {txt} | {(model_for(name) or '-').split('/')[-1]}{bt} |")

    md += ["\n## 訓練最後 8 輪平均 (隨機化環境, 3–25 cm 隨機目標)\n",
           "| 組 | 跌倒 | 頂點誤差 cm | 輪力 p95 N | 輪過載比例 | 腿扭力 p95 | 連桿 p95 N | 連桿超注意線比例 | 腿平均電流 A |",
           "|---|---|---|---|---|---|---|---|---|"]
    for g, name, _, _ in GROUPS:
        s = train_stats(name)
        f = lambda k, fmt: (fmt.format(s[k]) if k in s else "-")   # noqa: E731
        md.append(f"| {g} | {f('fall_rate', '{:.2f}')} | {f('jump_err_cm', '{:.1f}')} | {f('wheel_fn_p95', '{:.0f}')} | "
                  f"{f('wheel_over_rate', '{:.2f}')} | {f('tau_leg_p95', '{:.0f}')} | {f('coupler_p95', '{:.0f}')} | "
                  f"{f('coupler_over_rate', '{:.2f}')} | {f('i_leg_mean', '{:.2f}')} |")

    md += ["\n## 承受能力評估 (capacity_eval: 每高度 3 種子 × 名目 / 隨機化, 取最大; 頂點取平均)\n",
           "| 高度 | 組 | 頂點 cm | 起跳 腿扭力 | 起跳 連桿 N | 落地 輪 20 ms N | 落地 連桿 N | 每腿電流 A | 跌倒 |",
           "|---|---|---|---|---|---|---|---|---|"]
    for h in map(float, EVAL_H):
        for g, _, _, _ in GROUPS:
            rows = [r for r in (evals[g] or []) if abs(r["h"] - h) < 1e-6]
            if not rows:
                continue
            mx = lambda ph, k: max((r[ph][k] for r in rows if ph in r), default=float("nan"))   # noqa: E731
            md.append(f"| {h * 100:.0f} cm | {g} | {np.mean([r['c_max'] for r in rows]) * 100:.1f} | "
                      f"{max(mx('起跳', 'tau_hip'), mx('起跳', 'tau_knee')):.0f} | {mx('起跳', 'coupler'):.0f} | "
                      f"{mx('落地', 'fn20'):.0f} | {mx('落地', 'coupler'):.0f} | "
                      f"{max(mx('起跳', 'i_leg'), mx('落地', 'i_leg')):.0f} | {sum(r['fell'] for r in rows)}/{len(rows)} |")
    md.append("\n上限: 腿扭力 96 N·m (80 % 峰值)、連桿注意線 3000 / 過載 3400 N、單輪 20 ms 1000 N、每腿保險絲 15 A (跳躍必超, 僅供分電板選型)。")
    out = os.path.join(RUNS, "capacity", "ablation_25cm.md")
    open(out, "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))
    log("報表 → " + out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--only", nargs="+", default=None, help="只跑這些組 (B C)")
    a = ap.parse_args()
    if a.run:
        if not a.no_wait:
            wait_chain()
        for g, name, _, extra in GROUPS:
            if extra is None or (a.only and g not in a.only):
                continue
            if not os.path.exists(os.path.join(RUNS, name, "model_last.zip")) or \
                    not os.path.exists(os.path.join(RUNS, name, "best.json")):
                if not run(["train.py", *COMMON, "--name", name, *extra]):
                    continue
            m = model_for(name)
            run(["capacity_eval.py", "--ctrl", m, "--tag", f"ablation_{name}", "--heights", *EVAL_H])
        log("對照實驗完成")
    if a.run or a.report:
        report()


if __name__ == "__main__":
    main()
