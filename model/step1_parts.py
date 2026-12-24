# 讀每種零件的 STEP → 體積、重心、慣量（單位密度，零件座標 mm）＋網格。用 .venvs\cad 執行，4 程序平行
import os, sys, json, glob
from concurrent.futures import ProcessPoolExecutor
import numpy as np
K = os.environ.get("K1_CAD", "."); OUT = os.path.join(K, "sim_v7", "model", "parts"); os.makedirs(OUT, exist_ok=True)
DIRS = [os.path.join(K, d) for d in (r"電控配置_20261223\step", r"HIP版_v7_圓弧輕量\step\sw", r"手臂v2_包覆\step", r"傳接球臂\step", r"輪轂轉接器_20261220\step\sw",
        r"HIP版_v7_圓弧輕量\cad\螺絲_內六角\step", r"HIP版_v7_圓弧輕量\step")]
SWAP = {"v7_K1_box_v18P_A_PA6CF": "v7_K1_box_v18P2_A_PA6CF", "v7_K1_box_v18P_B_PA6CF": "v7_K1_box_v18P2_B_PA6CF"}   # 使用者實際列印的加強版箱體


def find(f):
    for d in DIRS:
        p = os.path.join(d, f + ".step")
        if os.path.exists(p): return p
    h = [p for p in glob.glob(os.path.join(K, "**", f + ".st*p"), recursive=True) if "備份" not in p]
    return h[0] if h else None


def work(a):
    f, small = a
    from build123d import import_step
    from OCP.GProp import GProp_GProps
    from OCP.BRepGProp import BRepGProp
    p = find(SWAP.get(f, f))
    if p is None: return f, None
    s = import_step(p); V = 0; C = np.zeros(3); parts = []
    for q in s.solids():
        g = GProp_GProps(); BRepGProp.VolumeProperties_s(q.wrapped, g); m = abs(g.Mass()); c = g.CentreOfMass(); I = g.MatrixOfInertia()
        parts.append((m, np.array([c.X(), c.Y(), c.Z()]), np.array([[I.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)]) * np.sign(g.Mass())))
    V = sum(m for m, _, _ in parts); C = sum(m * c for m, c, _ in parts) / V; I = np.zeros((3, 3))
    for m, c, i in parts: d = c - C; I += i + m * (d @ d * np.eye(3) - np.outer(d, d))
    vs, fs, n = [], [], 0
    if not small:
        v, t = s.tessellate(0.4, 0.35)
        vs = np.array([(x.X, x.Y, x.Z) for x in v]); fs = np.array(t)
        np.savez_compressed(os.path.join(OUT, f + ".npz"), v=vs.astype(np.float32), f=fs.astype(np.int32)); n = len(fs)
    return f, dict(src=p, vol=V, com=C.tolist(), I=I.tolist(), tris=n)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    P = json.load(open(os.path.join(K, "電控配置_20261223", "place_elec.json"), encoding="utf-8")); S = json.load(open(os.path.join(K, "電控配置_20261223", "screws_elec.json"), encoding="utf-8"))
    jobs = [(f, False) for f in sorted({e["file"] for e in P})] + [(f, True) for f in sorted({e["file"] for e in S})]
    R = {}
    with ProcessPoolExecutor(4) as ex:
        for f, r in ex.map(work, jobs): R[f] = r; print(f, "找不到" if r is None else "V=%.0f mm³ 面 %d" % (r["vol"], r["tris"]), flush=True)
    json.dump(R, open(os.path.join(OUT, "parts.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print("找不到：", [f for f, r in R.items() if r is None])
