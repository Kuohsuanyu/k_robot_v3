# 接近角度（度）對空載上階的影響：python yaw_sweep.py <onnx> [加重kg]
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim2sim"))
from suite import *
KS, AS, N = ("單階 10", "單階 17", "樓梯 30°（17/29", "斜坡 35"), (0, 5, 10, 15, 20, 30), 12
def j(a):
    key, A, k, o, pay = a; i = [n for n, c in enumerate(CASES) if c[0].startswith(key)][0]; nm, t, mu, kw, v = CASES[i]; rng = np.random.default_rng(900 + k); T = terrain(t, mu * rng.uniform(.9, 1.1), seed=k, **kw); m = build(T, "k1_v7.xml", mass_add=pay + rng.uniform(-2, 2)); g = T["goal"]; th = math.radians(A) * (1 if k % 2 else -1); P = make(o); r0 = P.reset
    def rs(): r0(); P.head = th
    P.reset = rs; r = run(m, P, (v, 0), T=4 + 2.5 * g / v, goal=(g, T["h"]), x0=rng.uniform(-.3, .3), y0=-2.6 * math.tan(th) * .8, yaw=th, noise=1., seed=k, delay=int(rng.integers(0, 4))); return key, A, r["result"] == "成功"
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); R = {}; pay = float(sys.argv[2]) if len(sys.argv) > 2 else 0.
    with ProcessPoolExecutor(6) as ex:
        for q in ex.map(j, [(key, A, k, sys.argv[1], pay) for key in KS for A in AS for k in range(N)], chunksize=4): R.setdefault(q[:2], []).append(q[2])
    tag = "_".join(os.path.normpath(sys.argv[1]).split(os.sep)[-2:]).replace("model_", "").replace(".onnx", ""); json.dump({key: {str(A): int(sum(R[key, A])) for A in AS} for key in KS}, open(os.path.join(ROOT, "results", "yaw_%s%s.json" % (tag, "_%gkg" % pay if pay else "")), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for key in KS: print("%-18s" % key, "  ".join("%d° %2d/%d" % (A, sum(R[key, A]), N) for A in AS))
