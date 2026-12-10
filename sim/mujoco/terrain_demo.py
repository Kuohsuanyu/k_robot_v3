"""地形測試: 8° 上坡 → 平台 → 8° 下坡 → 3 cm 減速丘 → 2 cm 台階 (上/下), 同一個 LQR 基準控制器。

用法 (mujoco_env):
    python terrain_demo.py            # 無畫面, 印結果, 存 log/terrain_run.npz/.json (Blender 用)
    python terrain_demo.py --view
    python terrain_demo.py --v 0.5    # 改巡航速度 (0.5 m/s 會卡在 3 cm 減速丘: 靜態爬需前傾 ~25°, 要靠速度)
"""
import argparse
import math
import os
import sys

import numpy as np
import mujoco
import mujoco.viewer

from dock_scene import load_scene, TERRAIN, RAMP_DEG
from wip_ctrl import Robot, set_pose, wheel_ground_force, pitch_deg, TrajLog, H_STAND

HERE = os.path.dirname(os.path.abspath(__file__))
X_START = -1.5


def run(v_cruise=0.8, view=False, visual=True, tag="terrain_run"):
    m = load_scene(terrain=True, visual=visual)
    d = mujoco.MjData(m)
    set_pose(m, d, x=X_START, h=H_STAND)
    rob = Robot(m, d)
    rob.start_standing(x=X_START)
    log = TrajLog(m, fps=30)
    rows = []
    v_cmd = 0.0
    viewer = mujoco.viewer.launch_passive(m, d) if view else None
    x_fin = TERRAIN["x_finish"]
    seg = [("平地", X_START, TERRAIN["x_ramp"]), ("上坡 8°", TERRAIN["x_ramp"], TERRAIN["x_ramp"] + 0.99),
           ("平台", TERRAIN["x_ramp"] + 0.99, TERRAIN["x_end_ramp"] - 0.99),
           ("下坡 8°", TERRAIN["x_end_ramp"] - 0.99, TERRAIN["x_end_ramp"]),
           ("減速丘 3 cm", TERRAIN["x_bump"] - 0.35, TERRAIN["x_bump"] + 0.35),
           ("台階 2 cm", TERRAIN["x_step"] - 0.35, TERRAIN["x_step"] + 0.95)]
    failed = None
    while d.time < 40.0:
        x = d.qpos[0]
        v_tgt = v_cruise if x < x_fin else 0.0
        if d.time < 1.0:
            v_tgt = 0.0
        v_cmd += float(np.clip(v_tgt - v_cmd, -0.8 * 0.002, 0.8 * 0.002))
        r = rob.balance(H_STAND, v_cmd)
        mujoco.mj_step(m, d)
        Fw = wheel_ground_force(m, d)
        log.maybe(d, "TERRAIN", h=float(d.qpos[2]), pitch=pitch_deg(d), v=r["xd"], tL=float(r["tL"]))
        if int(round(d.time / 0.002)) % 10 == 0:
            rows.append((d.time, x, d.qpos[2], pitch_deg(d), math.degrees(r["phi"]), r["xd"], v_cmd, r["tL"], r["tR"], Fw))
        if viewer is not None:
            if int(round(d.time / 0.002)) % 10 == 0:
                viewer.sync()
            if not viewer.is_running():
                break
        if abs(pitch_deg(d)) > 45 or d.qpos[2] < 0.25:
            failed = f"倒了 x={x:.2f} t={d.time:.1f}"
            break
        if x >= x_fin and abs(r["xd"]) < 0.02 and d.time > 5:
            break
    R = np.array(rows)
    res = dict(result=failed or "全程通過", t_end=round(d.time, 1), x_end=round(d.qpos[0], 2))
    seg_res = {}
    for name, a, b in seg:
        s = R[(R[:, 1] > a) & (R[:, 1] < b)]
        if len(s):
            seg_res[name] = dict(v=round(float(s[:, 5].mean()), 3), pitch_body=(round(float(s[:, 3].min()), 1), round(float(s[:, 3].max()), 1)),
                                 lean_phi=(round(float(s[:, 4].min()), 1), round(float(s[:, 4].max()), 1)),
                                 tau_wheel_peak=round(float(np.abs(s[:, 7:9]).max()), 1),
                                 F_ground_min=round(float(s[:, 9].min()), 0))
    res["segments"] = seg_res
    os.makedirs(os.path.join(HERE, "log"), exist_ok=True)
    np.savetxt(os.path.join(HERE, "log", tag + ".csv"), R, delimiter=",", fmt="%.4f",
               header="t,x,z,pitch_deg,phi_deg,v,v_cmd,tauL,tauR,F_ground", comments="")
    log.save(os.path.join(HERE, "log", tag + ".npz"),
             meta=dict(scene="terrain", terrain={k: v for k, v in TERRAIN.items()}, ramp_deg=RAMP_DEG, result=res))
    return res


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--v", type=float, default=0.8)
    a = ap.parse_args()
    res = run(a.v, a.view)
    print(res["result"], "t", res["t_end"], "x", res["x_end"])
    for k, v in res["segments"].items():
        print(f"  {k:10s} {v}")
