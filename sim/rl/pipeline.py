"""(舊版, 保留參考; 硬體變更後的整套重練請用 retrain_all.py) 依序訓練管線: 每一階段從上一階段的策略接著練, 練完自動跑地形評估 + 耐推測試。

    python pipeline.py                       # 列出各階段與狀態 (不執行)
    python pipeline.py --run                 # 從第一個還沒完成的階段開始, 一路跑到最後
    python pipeline.py --run --only rl_v3_terrain     # 只跑某一階段 (含評估)
    python pipeline.py --run --from rl_v3_terrain     # 從某階段開始
    python pipeline.py --eval-only           # 只重跑所有已完成階段的評估比較

版本規則 (README): 階段名稱先暫定 rl_vN_<貢獻>; 練完若評估沒有比上一版好, 改名成 exp_<說明> 並記錄在 README 實驗表,
不要佔用版本號。

所有階段都遵守馬達限制: 峰值扭力 80% (peak_frac 0.8) + 10 s 熱代理 RMS 不超額定 (jump_env / terrain_env 內建)。
"""
import autoaway  # 開始正式訓練時自動判斷是否開「我不在電腦前」
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

# (名稱, 說明, [指令...])  — 指令裡的 {prev} 會換成上一階段的 model_last.zip
STAGES = [
    ("rl_v2_jump", "跳躍 3–12 cm + 台階 (示範 BC/DAgger → PPO)", [
        ["bc_pretrain.py", "--task", "jump", "--name", "rl_v2_jump", "--iters", "8", "--steps", "50000", "--stairs", "0.2"],
        ["train.py", "--task", "jump", "--name", "rl_v2_jump", "--init", "runs/rl_v2_jump/model_bc.zip",
         "--stairs", "0.3", "--steps", "2e7", "--envs", "32", "--workers", "8"],
    ]),
    ("rl_v3_terrain", "地形課程: 上下坡 4–20°、碎石 S/M/L、亂石、上下樓梯、低摩擦 (自動跳台階)", [
        # 架構升級 (proprio.py): actor 加 10 幀歷史本體感測、critic 加特權資訊; 之後的階段自動沿用
        ["train.py", "--task", "terrain", "--name", "rl_v3_terrain", "--resume", "{prev}", "--jump-rate", "0.3",
         "--hist", "10", "--priv", "--steps", "3e7", "--envs", "32", "--workers", "8"],
    ]),
    ("rl_v4_dock", "從停靠站架起步 (蹲姿 → 站起 → 開走) + 地形維持", [
        ["train.py", "--task", "terrain", "--name", "rl_v4_dock", "--resume", "{prev}", "--dock", "0.3",
         "--jump-rate", "0.3", "--steps", "1e7", "--envs", "32", "--workers", "8"],
    ]),
]


def model_of(name):
    return os.path.join("runs", name, "model_last.zip")


def done(name):
    """階段真的練完: train.py 最後會印 "done ->" (訓練中每 100 萬步也會存 model_last.zip, 不能只看檔案在不在)"""
    if not os.path.exists(os.path.join(HERE, model_of(name))):
        return False
    log = os.path.join(HERE, "runs", name, "train.log")
    if name not in [s[0] for s in STAGES] or not os.path.exists(log):
        return True                                   # 管線外的舊版本 (rl_v1_walk)
    with open(log, encoding="utf-8", errors="ignore") as f:
        return "done ->" in f.read()                  # 只有 train.py 結尾會印


def run(cmd, log):
    print("  $", " ".join(cmd), flush=True)
    t = time.time()
    with open(log, "a", encoding="utf-8") as f:
        p = subprocess.run([PY] + cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    print(f"    → 結束碼 {p.returncode}, {(time.time() - t) / 60:.0f} 分鐘, log: {log}", flush=True)
    if p.returncode:
        sys.exit(f"失敗, 看 {log}")


def evaluate(upto):
    """地形評估 + 耐推測試: LQR 實機 + rl_v1_walk + 已完成的各階段"""
    names = ["lqr_real", "rl_v1_walk"] + [s[0] for s in STAGES[:upto + 1] if done(s[0])]
    models = ["lqr_real", model_of("rl_v1_walk")] + [model_of(n) for n in names[2:]]
    tag = "upto_" + names[-1]
    run(["terrain_eval.py", "--models", *models, "--names", *names, "--tag", tag],
        os.path.join(HERE, "runs", "terrain_eval", tag + ".log"))
    run(["bench.py", "--models", "lqr", *models, "--names", "LQR 理想", "LQR 實機", *names[1:], "--tag", tag,
         "--procs", "8"],
        os.path.join(HERE, "runs", "bench", tag + ".log"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--from", dest="start", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--no-eval", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "runs", "terrain_eval"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "runs", "bench"), exist_ok=True)

    print("階段                 狀態     說明")
    for n, desc, _ in STAGES:
        print(f"  {n:18s} {'完成' if done(n) else '未練':6s} {desc}")
    if a.eval_only:
        evaluate(len(STAGES) - 1)
        return
    if not a.run:
        print("\n加 --run 開始執行")
        return
    autoaway.on_train_start("pipeline.py --run")

    names = [s[0] for s in STAGES]
    i0 = names.index(a.start) if a.start else next((i for i, n in enumerate(names) if not done(n)), len(names))
    for i in range(i0, len(STAGES)):
        name, desc, cmds = STAGES[i]
        if a.only and name != a.only:
            continue
        prev = model_of(STAGES[i - 1][0]) if i > 0 else model_of("rl_v1_walk")
        print(f"\n=== {name}: {desc}", flush=True)
        os.makedirs(os.path.join(HERE, "runs", name), exist_ok=True)
        log = os.path.join(HERE, "runs", name, "train.log")
        for c in cmds:
            run([x.replace("{prev}", prev) for x in c], log)
        if not a.no_eval:
            evaluate(i)


if __name__ == "__main__":
    main()
