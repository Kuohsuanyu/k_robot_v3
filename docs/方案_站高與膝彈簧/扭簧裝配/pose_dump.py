"""(mujoco_env) 把指定站高的機器人姿勢 (每個視覺 geom 的世界位姿 + 大腿/小腿座標系) 存成 poses.json,
給 render_blender.py 擺網格用。網格本身沿用 sim/blender/export_meshes.py 產生的 cache/robot_meshes.npz。
純運動學 (mj_forward), 不跑動態、不連硬體。
    C:/Users/ag133/anaconda3/envs/mujoco_env/python.exe -B pose_dump.py
"""
import json
import math
import os
import sys

import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.normpath(os.path.join(HERE, "..", "..", "..", "sim", "mujoco"))
sys.path.insert(0, SIM)
from load_model import load  # noqa: E402
import wip_ctrl as W  # noqa: E402

# 髖高 (m): 伸直端限位附近 / 建議站高 700 / 蹲最低 (停靠站架以下)
POSES = {"extended": 0.852, "stand700": 0.700, "deep": 0.396}


def main():
    m = load(visual=True)
    d = mujoco.MjData(m)
    out = {}
    for name, h in POSES.items():
        W.set_pose(m, d, h=h)
        geoms = []
        for g in range(m.ngeom):
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            geoms.append(dict(mesh=m.mesh(m.geom_dataid[g]).name, body=m.body(m.geom_bodyid[g]).name,
                              pos=d.geom_xpos[g].tolist(), mat=d.geom_xmat[g].tolist()))
        frames = {b: dict(pos=d.xpos[m.body(b).id].tolist(), mat=d.xmat[m.body(b).id].tolist())
                  for b in ("base_link", "thigh_L", "shank_L", "wheel_L")}
        q = {j: float(d.qpos[m.jnt_qposadr[m.joint(j).id]]) for j in ("hip_L", "knee_L")}
        out[name] = dict(h=h, geoms=geoms, frames=frames, q=q)
        print(f"{name:9s} 髖高 {h*1000:.0f} mm  hip {math.degrees(q['hip_L']):6.1f}°  knee {math.degrees(q['knee_L']):6.1f}°  geoms {len(geoms)}")
    with open(os.path.join(HERE, "poses.json"), "w", encoding="utf-8") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
