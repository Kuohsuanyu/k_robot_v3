# 上樓梯時是抬腿還是跳：統計雙輪同時離地、單輪離地、最大側傾，並存逐格圖。python gait.py <策略.onnx> [圖檔]
import sys, os, json; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim2sim")); from mjsim import *; import suite; from concurrent.futures import ProcessPoolExecutor
C = [("單階 17 cm", dict(rise=.17, run=1., n=1), "stairs", .8), ("樓梯 30°（17/29cm）", dict(rise=.17, run=.2944, n=6), "stairs", .7), ("下樓梯 30°（17/29cm）", dict(rise=.17, run=.2944, n=6), "down", .5)]
def job(a):
    c, k, pol = a; nm, kw, t, v = C[c]; T = terrain(t, .9, **kw); m = build(T); S = []
    def rec(r):
        F = [False, False]
        for j in range(r.d.ncon):
            q = r.d.contact[j]
            for i, w in enumerate(r.w): F[i] |= w in (m.geom_bodyid[q.geom1], m.geom_bodyid[q.geom2])
        S.append((F[0], F[1], abs(math.degrees(r.roll())), abs(r.d.xpos[r.w[0]][2] - r.d.xpos[r.w[1]][2]), r.d.qpos[2]))
    r = run(m, suite.make(pol), (v, 0), T=4 + 2.5 * T["goal"] / v, goal=(T["goal"], T["h"]), z0=T.get("z0", 0), yaw=.02 * (k - 4), x0=.03 * k, noise=1., seed=k, frames=(rec, 1)); S = np.array(S, float)[200:]; both = (S[:, 0] + S[:, 1]) == 0; one = (S[:, 0] + S[:, 1]) == 1
    e = np.diff(np.r_[0, both.astype(int), 0]); L = np.where(e == -1)[0] - np.where(e == 1)[0]; return c, r["result"], both.mean(), (L.max() if len(L) else 0) * DT * 1e3, one.mean(), S[:, 2].max(), S[:, 3].max()
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); R = {}; O = []
    with ProcessPoolExecutor(6) as ex:
        for q in ex.map(job, [(c, k, sys.argv[1]) for c in range(3) for k in range(10)]): R.setdefault(q[0], []).append(q)
    for c, L in R.items(): ok = [q for q in L if q[1] == "成功"] or L; A = np.array([q[2:] for q in ok]); O.append(dict(case=C[c][0], ok=sum(q[1] == "成功" for q in L), both=A[:, 0].mean(), air_ms=A[:, 1].max(), one=A[:, 2].mean(), roll=A[:, 3].max(), dz=A[:, 4].max())); print("%-18s 成功 %d/10｜雙輪同時離地 %.1f%%（最長 %.0f ms）｜單輪離地 %.0f%%｜最大側傾 %.0f°｜兩輪最大高差 %.0f cm" % (C[c][0], O[-1]["ok"], 100 * A[:, 0].mean(), A[:, 1].max(), 100 * A[:, 2].mean(), A[:, 3].max(), 100 * A[:, 4].max()))
    json.dump(O, open(os.path.join(ROOT, "results", "gait.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
