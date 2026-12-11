"""硬體變更後「整套重新訓練」的總管線 (採購清單 / 重量 / 結構 / 軸承改了之後用)。

前置 (手動, 要 SolidWorks): 改 CAD → urdf/tools 重新產生模型 (見 docs/06_硬體變更與重新訓練.md 第 1 步);
限制值改 sim/rl/hw.py, 馬達規格改 sim/rl/motor_model.py。

    python retrain_all.py                         # 列出步驟與狀態 (不執行)
    python retrain_all.py --archive v1_20261211   # 先把目前所有結果搬到 runs/_gen/v1_20261211/ 再從頭練
    python retrain_all.py --run                   # 從第一個還沒完成的步驟一路跑到最後
    python retrain_all.py --run --from jump       # 從某步驟開始;  --only torque 只跑一步
    python retrain_all.py --run --auto-caps       # 扭力確認後自動寫 runs/stage_caps.json (各跳躍階段腿扭力上限)

步驟 (每步完成的判定 = 該步的產出檔存在):
  model    模型健檢: 印 hw 規格摘要 + check_model.py (MJCF 載入、質量、站姿)
  walk     走路 / 平衡: LQR 示範 → BC/DAgger → PPO          → runs/rl_v1_walk
  walk_ev  走路評估 + 耐推測試 (日常等級, 含輪過載判定)      → runs/rl_v1_walk/eval, runs/bench/<tag>
  torque   原地跳扭力確認 (示範控制器 × 扭力上限 45–80)       → runs/capacity/torque_check.md
  jump     原地跳逐級加高 3→5→10→15→20 cm, 每階段評估, 過載就停 → runs/exp_jump_*, runs/capacity/jump_chain.md
  terrain  地形課程 (從不過載的最高跳躍階段接著練, 沿用實機限制) → runs/rl_v3_terrain
  dock     停靠站架起步                                        → runs/rl_v4_dock
  report   GitHub 首頁展示 + 交接包                            → docs/showcase, 工作資料/biped_wheel_v1_pack_<日期>
"""
import argparse
import datetime
import glob
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
PY = sys.executable
RUNS = os.path.join(HERE, "runs")
sys.path.insert(0, HERE)
import hw  # noqa: E402

GEN_DIRS = ["rl_v1_walk", "rl_v2_jump", "rl_v3_terrain", "rl_v4_dock", "capacity", "jump_eval", "terrain_eval", "bench",
            "record", "stage_caps.json", "jump_chain.log"] + [os.path.basename(p) for p in glob.glob(os.path.join(RUNS, "exp_jump_*"))]
JOBS = ["--envs", "32", "--workers", "8"]            # 依 CPU 核心數調 (20 執行緒: 32 / 8)


def best_jump():
    """不過載的最高跳躍階段 → (run 名稱, 扭力上限, 軸承)"""
    import jump_stages as js
    best = None
    for k in sorted(js.STAGES):
        if os.path.exists(os.path.join(RUNS, "capacity", js.STAGES[k]["name"] + ".json")):
            over, sm = js.check(k)
            if not over:
                best = k
    if best is None:
        return None
    s = js.STAGES[best]
    return s["name"], s["cap"], s.get("brg", hw.LINK_BEARING_LEGACY)


def terrain_cmd():
    b = best_jump()
    if b is None:
        return None
    name, cap, _ = b                                 # 地形用目前選用的軸承 (hw.LINK_BEARING), 扭力上限沿用該階段
    return ["train.py", "--task", "terrain", "--name", "rl_v3_terrain", "--resume", f"runs/{name}/model_last.zip",
            "--real", "--tq-cap", str(cap), "--bearing", hw.LINK_BEARING, "--jump-rate", "0.3", "--hist", "10", "--priv",
            "--steps", "3e7", *JOBS]


STEPS = [
    ("model", "模型健檢 (hw 規格 + MJCF)", lambda: [["-c", "import hw; print(hw.summary())"], ["../mujoco/check_model.py"]],
     None),
    ("walk", "走路 / 平衡: LQR 示範 → BC/DAgger → PPO", lambda: [
        ["bc_pretrain.py", "--name", "rl_v1_walk", "--iters", "8"],
        ["train.py", "--name", "rl_v1_walk", "--init", "runs/rl_v1_walk/model_bc.zip", "--steps", "6e6", *JOBS]],
     "rl_v1_walk/model_last.zip"),
    ("walk_ev", "走路評估 + 耐推測試", lambda: [
        ["evaluate.py", "--run", "rl_v1_walk", "--video"],
        ["bench.py", "--models", "lqr", "runs/rl_v1_walk/model_last.zip", "--names", "LQR", "rl_v1_walk",
         "--tag", "lqr_vs_rl_v1"]],
     "bench/lqr_vs_rl_v1"),
    ("torque", "原地跳扭力確認 (決定各階段扭力上限)", lambda: [["jump_torque_check.py"]], "capacity/torque_check.md"),
    ("jump", "原地跳逐級加高 3→25 cm (過載就停)", lambda: [["jump_stages.py", "--chain", "3", "5", "10", "15", "20", "25"]],
     "jump_chain.log:完成"),
    ("terrain", "地形課程 (從最高不過載跳躍接著練)", lambda: [c for c in [terrain_cmd()] if c],
     "rl_v3_terrain/model_last.zip"),
    ("dock", "停靠站架起步", lambda: [
        ["train.py", "--task", "terrain", "--name", "rl_v4_dock", "--resume", "runs/rl_v3_terrain/model_last.zip",
         "--dock", "0.3", "--jump-rate", "0.3", "--steps", "1e7", *JOBS]],
     "rl_v4_dock/model_last.zip"),
    ("report", "GitHub 首頁展示 + 交接包", lambda: [["../../tools/showcase.py", "--push"], ["../../tools/make_pack.py"]],
     None),
]


def done(out):
    if out is None:
        return False
    if out.endswith(":完成"):                         # 串接: log 寫了「全部階段完成」或「過載 → 停止」才算
        p = os.path.join(RUNS, out.split(":")[0])
        t = open(p, encoding="utf-8", errors="ignore").read()[-3000:] if os.path.exists(p) else ""
        return "全部階段完成" in t or "→ 停止" in t
    return os.path.exists(os.path.join(RUNS, out))


def next_step():
    """第一個還沒完成、會訓練的步驟 (控制台「接著訓練」用); 全部完成 → None"""
    return next((n for n, _, _, out in STEPS if out is not None and not done(out)), None)


def auto_caps():
    """扭力確認 → 各階段腿扭力上限: 3/5/10 cm = 能穩定跳到 (0 跌倒、最低頂點 ≥ 目標 70 %) 的最低上限 + 5;
    15/20 cm 依 10 cm 的值等比外推 (原設定 65 → 75 / 90), 且不超過 80 % 峰值"""
    rows = json.load(open(os.path.join(RUNS, "capacity", "torque_check.json"), encoding="utf-8"))
    caps = {}
    for k, h in ((3, 0.03), (5, 0.05), (10, 0.10)):
        ok = sorted({r["cap"] for r in rows if r["h"] == h} - {r["cap"] for r in rows if r["h"] == h and
                                                               (r["fell"] or r["c_max"] < 0.7 * h)})
        caps[k] = min(ok) + 5 if ok else None
    if caps[10]:
        caps[15] = min(round(caps[10] * 75 / 65), hw.LEG_TQ_PEAK)
        caps[20] = min(round(caps[10] * 90 / 65), hw.LEG_TQ_PEAK)
        caps[25] = hw.LEG_TQ_PEAK                     # 25 cm 一律用到 80 % 峰值上限
    caps = {str(k): int(v) for k, v in caps.items() if v}
    caps["_note"] = f"retrain_all.py --auto-caps {datetime.date.today()} (由 torque_check.json)"
    json.dump(caps, open(os.path.join(RUNS, "stage_caps.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("各階段腿扭力上限 →", caps, flush=True)


def busy():
    """最近 5 分鐘還有 train.log 在寫 → 有訓練在跑"""
    return [p for p in glob.glob(os.path.join(RUNS, "*", "train.log")) if time.time() - os.path.getmtime(p) < 300]


def archive(tag):
    dst = os.path.join(RUNS, "_gen", tag)
    os.makedirs(dst, exist_ok=True)
    moved = []
    for n in GEN_DIRS:
        p = os.path.join(RUNS, n)
        if os.path.exists(p):
            shutil.move(p, os.path.join(dst, n))
            moved.append(n)
    with open(os.path.join(dst, "_gen_info.json"), "w", encoding="utf-8") as f:
        json.dump(dict(date=str(datetime.datetime.now()), hw=hw.summary(), moved=moved), f, ensure_ascii=False, indent=1)
    print(f"已封存 {len(moved)} 項 → {dst}", flush=True)


def run(cmd, log=None):
    """執行一個指令; log = 同時寫進這個檔 (串接的完成判定讀它)"""
    print(">>", "python", " ".join(cmd), flush=True)
    full = [PY, "-u", *cmd] if cmd[0] == "-c" else [PY, "-u", os.path.normpath(os.path.join(HERE, cmd[0])), *cmd[1:]]
    p = subprocess.Popen(full, cwd=HERE, env=dict(os.environ, PYTHONIOENCODING="utf-8"), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    f = open(log, "w", encoding="utf-8") if log else None
    for line in p.stdout:
        print(line, end="", flush=True)
        if f:
            f.write(line)
            f.flush()
    if f:
        f.close()
    r = p
    if p.wait():
        sys.exit(f"失敗: {' '.join(cmd)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--from", dest="frm", choices=[s[0] for s in STEPS])
    ap.add_argument("--only", choices=[s[0] for s in STEPS])
    ap.add_argument("--archive", metavar="TAG", help="先把目前結果搬到 runs/_gen/TAG/ (之後從頭練)")
    ap.add_argument("--auto-caps", action="store_true", help="扭力確認後自動寫 runs/stage_caps.json")
    ap.add_argument("--force", action="store_true", help="有訓練在跑也照做")
    a = ap.parse_args()
    print(hw.summary(), "\n", flush=True)
    if (a.archive or a.run) and busy() and not a.force:
        sys.exit("有訓練正在跑 (最近 5 分鐘有 train.log 更新): " + ", ".join(os.path.relpath(p, HERE) for p in busy())
                 + "\n等它結束, 或加 --force")
    if a.archive:
        archive(a.archive)
    for name, desc, _, out in STEPS:
        print(f"  {'✓' if done(out) else '·'} {name:8s} {desc}" + (f"   → runs/{out}" if out else ""))
    if not a.run:
        print("\n加 --run 執行 (已完成的步驟會跳過; --from / --only 指定)")
        return
    names = [s[0] for s in STEPS]
    todo = [a.only] if a.only else names[names.index(a.frm):] if a.frm else names
    for name, desc, cmds, out in STEPS:
        if name not in todo or (done(out) and not (a.only or a.frm == name)):
            continue
        print(f"\n===== {name}: {desc} =====", flush=True)
        cl = cmds()
        if not cl:
            print("  (沒有可用的上一階段結果, 略過)")
            continue
        for c in cl:
            run(c, log=os.path.join(RUNS, "jump_chain.log") if c[0] == "jump_stages.py" else None)
        if name == "torque" and a.auto_caps:
            auto_caps()
    print("\n全部步驟完成", flush=True)


if __name__ == "__main__":
    main()
