"""原地跳承受能力評估: 每個物理子步 (2 ms) 記錄會讓硬體壞掉的量, 分「起跳」與「落地」兩段看峰值。

量測 (每次跳躍):
  - 馬達扭力峰值 (髖 / 膝 RS04, 輪 RS03) 與占峰值扭力 %, 貼著 80 % 上限的時間
  - 關節極限 (機械限位) 撞擊力: MuJoCo 限位約束力 → 換成等效扭力 (N·m)
  - 單輪法向力: 20 ms 平均 (訓練用) 與 2 ms 原始峰值
  - 連桿 (平行四連桿 coupler) 軸向力 = 膝扭力 / (R_CRANK · |sin φ|), φ = knee + 187.8°;
    每個銷 2 顆 6800 分擔 → 每顆軸承徑向力
  - 每腿母線電流峰值 (分電板每腿 15 A 保險絲 / 熱插拔限流)
  - 機身垂直加速度峰值 (g)

    python capacity_eval.py --ctrl runs/rl_v2_jump/model_last.zip --tag rl_v2
    python capacity_eval.py --ctrl jump_expert --tag expert
輸出 runs/capacity/<tag>.json / .md
"""
import argparse
import json
import math
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import motor_model as mm   # noqa: E402
import hw                  # noqa: E402

R_CRANK = hw.R_CRANK       # m (cad/v1/params.py)
PSI0 = hw.PSI0_DEG          # deg; φ = knee + PSI0 (站姿 knee −117.08° → φ 70.7°, 與 CAD 一致)
BRG_6800_C0 = 840.0        # N, 6800 基本靜額定負荷 (NSK / Koyo 型錄) — 舊設計每孔 2 顆
LINK_LIMIT = hw.BEARINGS[hw.LINK_BEARING_LEGACY]["warn"]   # 預設 (舊 run); 新 run 依 env_cfg 的 link_bearing / cpl_soft
WHEEL_RATED, WHEEL_PEAK = hw.WHEEL_FN_RATED, hw.WHEEL_FN_PEAK

_orig_step = mujoco.mj_step
REC = None                 # 每個子步記錄 (錄製中為 list)


def _patched_step(m, d):
    _orig_step(m, d)
    if REC is not None and ENV is not None:
        e = ENV
        lim = np.zeros(m.njnt)
        for i in range(d.nefc):
            if d.efc_type[i] == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT:
                lim[d.efc_id[i]] = max(lim[d.efc_id[i]], abs(d.efc_force[i]))
        REC.append(dict(tau=d.actuator_force[e.act_id].copy(), w=d.actuator_velocity[e.act_id].copy(),
                        fn=e._wheel_normal().copy(), lim=lim[LEG_J].copy(),
                        knee=np.array([d.qpos[m.jnt_qposadr[j]] for j in KNEE_J]),
                        vz=float(d.qvel[2]), t=float(d.time)))


mujoco.mj_step = _patched_step
ENV, LEG_J, KNEE_J = None, None, None


def jump_once(spec, h, seed, randomize, env_kw=None, expert_kw=None):
    global ENV, REC, LEG_J, KNEE_J
    import jump_env as je
    import bench
    env = je.JumpEnv(seed=seed, stairs=0.0, push=False, randomize=randomize, **(env_kw or {}))
    ENV = env
    m = env.m
    LEG_J = [m.joint(n).id for n in ("hip_L", "knee_L", "hip_R", "knee_R")]
    KNEE_J = [m.joint(n).id for n in ("knee_L", "knee_R")]
    t_j = 75
    env.trigger_fn = lambda e: h if e.t == t_j else None
    if spec == "jump_expert":
        from jump_expert import JumpExpert
        ex = JumpExpert(env, **(expert_kw or {}))
        act = lambda o: ex.act(o)          # noqa: E731
        reset = lambda: ex.reset()         # noqa: E731
    else:
        c = bench._make_ctrl(spec)
        act, reset = c.act, (lambda: c.reset(env))
    obs, _ = env.reset(seed=seed)
    reset()
    env.fixed_cmd, env.cmd = (0.0, 0.0), np.array([0.0, 0.0])
    REC = []
    fell, apex_t, cmax, t0 = False, None, 0.0, None
    for k in range(int(4.0 * 50)):
        obs, r, term, trunc, info = env.step(act(obs))
        if k == 10:
            REC.clear()                      # 開頭沉降不算
        if env.t == t_j + 1:
            t0 = float(env.d.time)
        if info.get("air") and info["clear"] > cmax:
            cmax, apex_t = float(info["clear"]), float(env.d.time)
        if term:
            fell = True
            break
    R, REC = REC, None
    ENV = None
    T = np.array([x["t"] for x in R])
    TAU = np.array([x["tau"] for x in R])
    FN = np.array([x["fn"] for x in R])
    LIM = np.array([x["lim"] for x in R])
    KN = np.degrees(np.array([x["knee"] for x in R]))
    VZ = np.array([x["vz"] for x in R])
    P = mm.bus_power(TAU, np.array([x["w"] for x in R]))
    ILEG = np.stack([P[:, :3].sum(1), P[:, 3:].sum(1)], 1) / mm.V_BUS
    FN20 = np.array([np.convolve(FN[:, i], np.ones(10) / 10, mode="same") for i in range(2)]).T
    tau_knee = TAU[:, [1, 4]]
    F_cpl = np.abs(tau_knee) / (R_CRANK * np.maximum(np.abs(np.sin(np.radians(KN + PSI0))), 0.05))
    AZ = np.gradient(VZ, T) / 9.81 + 1.0  # 機身「感受」到的 g (靜止 = 1)
    split = apex_t if apex_t is not None else (t0 + 0.6 if t0 else T[len(T) // 2])
    win = (T >= (t0 or T[0]) - 0.1) & (T <= split + 0.8)
    ph = {"起跳": win & (T < split), "落地": win & (T >= split)}
    tp = mm._TPEAK
    out = dict(spec=spec, h=h, seed=seed, randomize=randomize, fell=fell, c_max=cmax,
               knee_min=float(KN[win].min()) if win.any() else float("nan"))
    for name, mk in ph.items():
        if not mk.any():
            continue
        out[name] = dict(
            tau_hip=float(np.abs(TAU[mk][:, [0, 3]]).max()), tau_knee=float(np.abs(TAU[mk][:, [1, 4]]).max()),
            tau_wheel=float(np.abs(TAU[mk][:, [2, 5]]).max()),
            sat_ms=float(2.0 * (np.abs(TAU[mk][:, [0, 1, 3, 4]]) > 0.98 * 0.8 * tp[0]).any(1).sum()),
            limit_hit=float(LIM[mk].max()),
            fn_raw=float(FN[mk].max()), fn20=float(FN20[mk].max()),
            coupler=float(F_cpl[mk].max()), i_leg=float(ILEG[mk].max()),
            g_peak=float(AZ[mk].max()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctrl", default="runs/rl_v2_jump/model_last.zip")
    ap.add_argument("--tag", default="rl_v2")
    ap.add_argument("--heights", type=float, nargs="+", default=[0.03, 0.05, 0.08, 0.10, 0.12])
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    env_kw = {}
    if a.ctrl != "jump_expert":                       # 用該模型訓練時的實機限制 (扭力上限) 評估
        import biped_env as be
        c = be.load_cfg(os.path.dirname(os.path.abspath(a.ctrl)))
        env_kw = {k: c[k] for k in ("real", "tq_cap", "cpl_soft", "link_bearing") if c.get(k) is not None}
        if env_kw:
            print("評估環境", env_kw)
    rows = []
    for h in a.heights:
        for s in range(a.seeds):
            for rnd in (False, True):
                r = jump_once(a.ctrl, h, s, rnd, env_kw=env_kw)
                rows.append(r)
                L = r.get("落地", {})
                print(f"h {h*100:4.0f} cm seed {s} {'DR' if rnd else '名目'}  頂點 {r['c_max']*100:5.1f}  "
                      f"落地: 輪 raw {L.get('fn_raw', 0):6.0f} / 20ms {L.get('fn20', 0):5.0f} N  膝 {L.get('tau_knee', 0):5.1f}  "
                      f"限位 {L.get('limit_hit', 0):6.1f}  連桿 {L.get('coupler', 0):5.0f} N  {'跌倒' if r['fell'] else ''}")
    out = os.path.join(HERE, "runs", "capacity")
    os.makedirs(out, exist_ok=True)
    brg = hw.bearing_of(env_kw)
    keys = [("tau_hip", "髖扭力 N·m", 120 * hw.PEAK_FRAC), ("tau_knee", "膝扭力 N·m", 120 * hw.PEAK_FRAC),
            ("tau_wheel", "輪扭力 N·m", 60 * hw.PEAK_FRAC), ("sat_ms", "貼 80% 上限時間 ms", None),
            ("limit_hit", "撞機械限位 N·m", 0.0), ("fn_raw", "單輪力 2 ms 原始 N", WHEEL_PEAK),
            ("fn20", "單輪力 20 ms 平均 N", WHEEL_PEAK), ("coupler", f"連桿力 N ({brg} 注意線)", env_kw.get("cpl_soft", hw.BEARINGS[brg]["warn"])),
            ("i_leg", "每腿母線電流 A", hw.FUSE_A_PER_LEG), ("g_peak", "機身加速度 g", None)]
    md = [f"# 原地跳承受能力 — {a.tag} (`{a.ctrl}`)\n",
          "每格 = 該高度所有種子 (名目 + 隨機化) 的最大值; 上限欄 = 使用者規則 / 元件額定\n"]
    for ph in ("起跳", "落地"):
        md.append(f"\n## {ph}\n\n| 量 | 上限 | " + " | ".join(f"{h*100:.0f} cm" for h in a.heights) + " |")
        md.append("|---|---|" + "---|" * len(a.heights))
        for k, lab, lim in keys:
            cells = []
            for h in a.heights:
                v = [r[ph][k] for r in rows if r["h"] == h and ph in r]
                cells.append(f"{max(v):.0f}" if v else "-")
            md.append(f"| {lab} | {'' if lim is None else f'{lim:.0f}'} | " + " | ".join(cells) + " |")
    md.append("\n頂點 (cm): " + ", ".join(
        f"{h*100:.0f}→{np.mean([r['c_max'] for r in rows if r['h'] == h])*100:.1f}" for h in a.heights)
        + f"; 跌倒 {sum(r['fell'] for r in rows)}/{len(rows)}")
    open(os.path.join(out, a.tag + ".md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(rows, open(os.path.join(out, a.tag + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
