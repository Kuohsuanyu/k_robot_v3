# 載重與重心高度對成功率的影響：python com_sweep.py <onnx>
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim2sim"))
from suite import *
KS = ("斜坡 35", "單階 13", "樓梯 30°（17/29")
def j(a):
    key, pay, dz, k, o = a; i = [n for n, c in enumerate(CASES) if c[0].startswith(key)][0]; nm, t, mu, kw, v = CASES[i]; rng = np.random.default_rng(k); T = terrain(t, mu, seed=k, **kw); m = build(T, "k1_v7.xml", mass_add=pay); b = mujoco.mj_name2id(m, 1, "base_link"); m.body_ipos[b][2] += dz; mujoco.mj_setConst(m, mujoco.MjData(m)); g = T["goal"]
    return key, pay, dz, run(m, make(o), (v, 0), T=4 + 2.5 * g / v, goal=(g, T["h"]), x0=rng.uniform(-.3, .3), yaw=rng.uniform(-.08, .08), noise=1., seed=k)["result"] == "成功"
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); R = {}
    with ProcessPoolExecutor(6) as ex:
        for q in ex.map(j, [(key, p, z, k, sys.argv[1]) for key in KS for p in (0, 5) for z in (0., .05, .10) for k in range(8)]): R.setdefault(q[:3], []).append(q[3])
    for key in KS: print(key, "｜".join("+%d kg 重心高%+.0f cm：%d/8" % (p, z * 100, sum(R[key, p, z])) for p in (0, 5) for z in (0., .05, .10)))
