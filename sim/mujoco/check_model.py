"""模型健檢: 載入 MJCF 與 URDF、列質量/關節、站姿重心、被動掉落 2 秒 (預期會倒, 因為還沒有控制器)
用法: conda activate mujoco_env && python check_model.py
"""
import os, math
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
from load_model import load, MESH
m = load()
d = mujoco.MjData(m)
print(f"MJCF ok: nbody={m.nbody} njnt={m.njnt} nu={m.nu} 總質量={sum(m.body_mass):.3f} kg")
for i in range(m.njnt):
    j = m.joint(i)
    if j.type[0] == 3:
        print(f"  joint {j.name:8s} range(deg)={np.degrees(j.range).round(1)}")

k = m.key("stand").id
mujoco.mj_resetDataKeyframe(m, d, k)
mujoco.mj_forward(m, d)
com = d.subtree_com[1]
wl = d.body("wheel_L").xpos
print(f"站姿: 髖高 {d.body('base_link').xpos[2]:.3f} m, 輪心 z {wl[2]:.3f} (輪半徑 0.254 -> 應~0.254)")
print(f"整機重心 x={com[0]*1000:+.1f} mm (相對髖軸), 輪軸 x={wl[0]*1000:+.1f} mm, 重心高 {com[2]:.3f} m")
print(f"-> 平衡時機身需前傾/後仰約 {math.degrees(math.atan2(com[0]-wl[0], com[2]-wl[2])):+.2f} deg 讓重心落在輪軸上方")

# URDF 也能被 MuJoCo 讀 (Isaac Lab 用同一份)
urdf = os.path.normpath(os.path.join(HERE, "..", "..", "urdf", "biped_wheel_v1.urdf"))
txt = open(urdf, encoding="utf-8").read().replace(
    "<robot name=\"biped_wheel_v1\">",
    "<robot name=\"biped_wheel_v1\"><mujoco><compiler discardvisual=\"false\" strippath=\"true\"/></mujoco>")
import re
assets = {os.path.basename(fn): open(os.path.join(MESH, os.path.basename(fn)), "rb").read()
          for fn in set(re.findall(r'filename="([^"]+)"', txt))}
mu = mujoco.MjModel.from_xml_string(txt, assets)
print(f"URDF ok: nbody={mu.nbody} njnt={mu.njnt} 總質量={sum(mu.body_mass):.3f} kg")

# 被動掉落
mujoco.mj_resetDataKeyframe(m, d, k)
for i in range(1000):
    mujoco.mj_step(m, d)
q = d.qpos[3:7]
pitch = math.degrees(math.asin(max(-1, min(1, 2 * (q[0] * q[2] - q[3] * q[1])))))
print(f"無控制 2 s 後: 機身高 {d.qpos[2]:.3f} m, pitch {pitch:+.1f} deg (會倒是正常的)")
