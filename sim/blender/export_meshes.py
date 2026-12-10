"""(mujoco_env) 把 MuJoCo 編譯後的視覺網格 (已在 geom 座標系, 單位 m) 存成 cache/robot_meshes.npz,
Blender 端直接用 log 裡的 body 位姿 × geom 局部位姿擺放 → 與模擬完全一致 (MuJoCo 會把網格重新置中, 不能直接用原 STL)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "mujoco"))
from load_model import load
m = load(visual=True)
out = {}
for i in range(m.nmesh):
    name = m.mesh(i).name
    va, vn = m.mesh_vertadr[i], m.mesh_vertnum[i]
    fa, fn = m.mesh_faceadr[i], m.mesh_facenum[i]
    out[name + "__v"] = m.mesh_vert[va:va + vn].astype(np.float32)
    out[name + "__f"] = m.mesh_face[fa:fa + fn].astype(np.int32)
    print(f"{name:28s} v {vn:7d} f {fn:7d}")
os.makedirs(os.path.join(HERE, "cache"), exist_ok=True)
np.savez_compressed(os.path.join(HERE, "cache", "robot_meshes.npz"), **out)
