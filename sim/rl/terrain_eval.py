"""地形 / 站架起步比較: 每種地形 × 每個難度 × 3 次 (不同碎石排列 / 出生偏移), 找出各控制器能過的最高等級。

    python terrain_eval.py --models lqr_real runs/rl_v1_walk/model_last.zip --names "LQR 實機" "RL v1 走路"
    python terrain_eval.py --models lqr_real runs/rl_v1_walk/model_last.zip runs/rl_v3_terrain/model_last.zip --tag v3
    python terrain_eval.py ... --only gravel_l,dock          # 只跑部分地形

規則: 出生在格子中心面向 +x, 前進指令 0.6 m/s 跑 8 s (會穿過該格地形), 沒倒且前進 ≥ 2.5 m = 成功;
     3 次中 ≥ 2 次成功才算過這個等級。台階邊緣會自動下跳躍指令 (只有跳躍 / 地形模型會用)。
站架起步: RL = 從坐在站架上開始, 2 s 後給前進 0.5 m/s, 10 s 內沒倒且離開站架 ≥ 1.5 m = 成功;
     LQR = sim/mujoco/dock_standup_demo.py 的狀態機 (伸腿 → 起身 → 平衡 → 開走), 當作非 RL 基準。
輸出 runs/terrain_eval/<tag>/: results.json、table.md、heatmap.png
"""
import argparse
import json
import math
import multiprocessing
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import terrain as tr  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
TRIALS, NEED = 3, 2
T_RUN, VX = 8.0, 0.6

_W = {}


def _env(seed):
    from terrain_env import TerrainEnv
    if ("env", seed) not in _W:
        _W[("env", seed)] = TerrainEnv(seed=seed, terrain_seed=seed, randomize=False, push=False, jump_rate=0.0)
    return _W[("env", seed)]


def _ctrl(m):
    import bench
    if m not in _W:
        _W[m] = bench._make_ctrl(m)
    return _W[m]


def run_tile(m, row, lvl, trial):
    env = _env(trial)
    env.fixed_cmd = (VX, 0.0)
    env.reset(options=dict(row=row, level=lvl))
    env.cmd = np.array([VX, 0.0])
    env._move_robot(0.0, (trial - 1) * 0.3, 0.0)
    c = _ctrl(m)
    c.reset(env)
    obs = env._obs()
    x0 = env.d.qpos[:2].copy()
    ipk, fell, e_v = 0.0, False, []
    for k in range(int(T_RUN * 50)):
        obs, _, te, trn, info = env.step(c.act(obs))
        ipk = max(ipk, float(info["i_leg_peak"].max()))
        e_v.append(abs(info["vx"] - VX))
        if te:
            fell = True
            break
        if trn:
            break
    moved = float(env.d.qpos[0] - x0[0])
    return dict(ok=(not fell) and moved >= 2.5, fell=fell, moved=round(moved, 2), i_peak=round(ipk, 1),
                vx_err=round(float(np.mean(e_v)), 3))


def run_dock_rl(m, trial):
    env = _env(trial)
    env.fixed_cmd = None
    env.reset(options=dict(dock=True, dock_idx=trial % len(env.T.docks)))
    env.dock_hold = 100
    c = _ctrl(m)
    c.reset(env)
    obs = env._obs()
    x0 = env.d.qpos[:2].copy()
    t_stand, fell, ipk = None, False, 0.0
    for k in range(500):
        obs, _, te, trn, info = env.step(c.act(obs))
        ipk = max(ipk, float(info["i_leg_peak"].max()))
        if t_stand is None and env._base_h() > be_H_NOM() - 0.03:
            t_stand = round(k * 0.02, 2)
        if te:
            fell = True
            break
    moved = float(env.d.qpos[0] - x0[0])
    return dict(ok=(not fell) and moved >= 1.5, fell=fell, moved=round(moved, 2), t_stand=t_stand, i_peak=round(ipk, 1))


def be_H_NOM():
    import biped_env
    return biped_env.H_NOM


def run_dock_lqr():
    sys.path.insert(0, os.path.join(HERE, "..", "mujoco"))
    import dock_standup_demo as dsd
    res, R = dsd.run(False, tag="eval_dock", visual=False)
    ok = "FAILED" not in res and res.get("final_phase") == "LEAVE"
    return dict(ok=ok, fell="FAILED" in res, t_stand=round(res.get("t_BALANCE", 0) - res.get("t_EXTEND", 0), 2),
                peak_torque=res.get("peak_torque_standup_Nm"))


def job(arg):
    m, row = arg
    import torch
    torch.set_num_threads(1)
    if row == "dock":
        if m.startswith("lqr"):
            r = run_dock_lqr()
            return [[r] * TRIALS]
        return [[run_dock_rl(m, t) for t in range(TRIALS)]]
    out, bad = [], 0
    for lvl in range(tr.N_LEVEL):
        if bad >= 2:
            out.append([dict(ok=False, skipped=True)] * TRIALS)
            continue
        rr = [run_tile(m, row, lvl, t) for t in range(TRIALS)]
        out.append(rr)
        bad = bad + 1 if sum(r["ok"] for r in rr) < NEED else 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["lqr_real", "runs/rl_v1_walk/model_last.zip"])
    ap.add_argument("--names", nargs="+", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--only", default=None, help="逗號分隔的地形名稱 (terrain.ROWS)")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    names = a.names or [({"lqr": "LQR 理想", "lqr_real": "LQR 實機"}.get(m) or
                         os.path.basename(os.path.dirname(os.path.abspath(m)))) for m in a.models]
    rows = [r for r in tr.ROWS if a.only is None or r in a.only.split(",")]
    tag = a.tag or "_vs_".join(names)
    out = os.path.join(HERE, "runs", "terrain_eval", tag)
    os.makedirs(out, exist_ok=True)
    jobs = [(m, r) for m in a.models for r in rows]
    with multiprocessing.Pool(min(a.procs, len(jobs))) as pool:
        res_j = pool.map(job, jobs, chunksize=1)
    res = {r: {} for r in rows}
    for (m, r), rr in zip(jobs, res_j):
        n = names[a.models.index(m)]
        succ = [sum(x["ok"] for x in lv) for lv in rr]
        best = None
        for i, k in enumerate(succ):
            if k < (NEED if r != "dock" else NEED):
                break
            best = i
        res[r][n] = dict(succ=succ, max_level=best, runs=rr)
        print(f"{tr.ROW_NAME[r]:6s} {n:12s} 成功次數/等級 {succ}  最高等級 {best}", flush=True)
    json.dump(dict(rows=rows, names=names, trials=TRIALS, need=NEED, results=res), open(os.path.join(out, "results.json"), "w",
              encoding="utf-8"), ensure_ascii=False, indent=1, default=str)

    # 表格: 每種地形能過的最高等級 (附實際參數)
    md = [f"每個等級 {TRIALS} 次, ≥ {NEED} 次成功才算過; 前進 0.6 m/s × 8 s, 沒倒且前進 ≥ 2.5 m = 成功", "",
          "| 地形 | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for r in rows:
        cells = []
        for n in names:
            v = res[r][n]
            if r == "dock":
                cells.append(f"{v['succ'][0]}/{TRIALS} 成功")
                continue
            ml = v["max_level"]
            if ml is None:
                cells.append("—")
            else:
                val, unit = tr.level_value(r, ml)
                cells.append(f"Lv{ml} ({val} {unit})" + (" 全過" if ml == tr.N_LEVEL - 1 else ""))
        md.append(f"| {tr.ROW_NAME[r]} | " + " | ".join(cells) + " |")
    open(os.path.join(out, "table.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))

    # 熱圖: 每個控制器一張, 列 = 地形, 欄 = 等級, 顏色 = 成功次數
    tiles = [r for r in rows if r != "dock"]
    if tiles:
        fig, axs = plt.subplots(1, len(names), figsize=(3.2 * len(names) + 1.5, 0.42 * len(tiles) + 1.6), squeeze=False)
        for ax, n in zip(axs[0], names):
            M = np.array([res[r][n]["succ"] for r in tiles], float)
            ax.imshow(M, cmap="Greens", vmin=0, vmax=TRIALS, aspect="auto")
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    ax.text(j, i, f"{int(M[i, j])}", ha="center", va="center", fontsize=8,
                            color="white" if M[i, j] >= 2 else "black")
            ax.set_title(n)
            ax.set_xticks(range(tr.N_LEVEL))
            ax.set_xticklabels([f"Lv{l}" for l in range(tr.N_LEVEL)], fontsize=8)
            ax.set_yticks(range(len(tiles)))
            ax.set_yticklabels([tr.ROW_NAME[r] for r in tiles] if ax is axs[0][0] else [], fontsize=9)
        fig.suptitle(f"地形通過次數 (每格 {TRIALS} 次, 盲走, 前進 0.6 m/s)")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "heatmap.png"), dpi=110)
    print("->", out)


if __name__ == "__main__":
    main()
