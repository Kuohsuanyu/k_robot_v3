# 指令速度與機身高度對成功率的影響：python cmd_sweep.py <onnx> [加重kg]
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim2sim"))
from suite import *
KS = ("單階 10", "單階 17", "樓梯 30°（17/29", "斜坡 45° μ1.3")
def j(a):
    key, v, h, k, o, pay = a; i = [n for n, c in enumerate(CASES) if c[0].startswith(key)][0]; nm, t, mu, kw, _ = CASES[i]; rng = np.random.default_rng(500 + k); T = terrain(t, mu * rng.uniform(.9, 1.1), seed=k, **kw); m = build(T, "k1_v7.xml", mass_add=pay + rng.uniform(-2, 2)); g = T["goal"]
    return key, v, h, run(m, make(o), (v, 0, h), T=4 + 2.5 * g / v, goal=(g, T["h"]), x0=rng.uniform(-.3, .3), y0=rng.uniform(-.3, .3), yaw=rng.uniform(-.08, .08), noise=1., seed=k, delay=int(rng.integers(0, 4)))["result"] == "成功"
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); R = {}; pay = float(sys.argv[2]) if len(sys.argv) > 2 else 0.; VS, HS, N = (.5, .8, 1.0), (.42, .45, .50, .54), 12
    with ProcessPoolExecutor(6) as ex:
        for q in ex.map(j, [(key, v, h, k, sys.argv[1], pay) for key in KS for v in VS for h in HS for k in range(N)], chunksize=4): R.setdefault(q[:3], []).append(q[3])
    for key in KS:
        print(key)
        for v in VS: print("  %.1f m/s  " % v + "  ".join("高%.2f %2d/%d" % (h, sum(R[key, v, h]), N) for h in HS))
