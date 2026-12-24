# 輪胎軟硬對單輪衝擊力的影響：python tire.py <策略.onnx>。以「站立時輪胎下沉量」當刻度，方便和實物對照（量法：載重前後量輪軸高度差）
import sys, os, json; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim2sim")); import mjsim; from mjsim import *; from concurrent.futures import ProcessPoolExecutor; import suite
C = [("下樓梯 30°（17/29cm）", dict(rise=.17, run=.2944, n=6), "down", .5), ("下單階 10 cm", dict(rise=.10, run=1., n=1), "down", .6), ("單階 8 cm", dict(rise=.08, run=1., n=1), "stairs", .8)]
def mod(m, tc):
    m.geom_solref[:] = [tc, .8]      # 地面和輪胎一起設，避免兩者混合後看不出實際值
def job(a):
    c, tc, k, pol = a; nm, kw, t, v = C[c]; T = terrain(t, .9, **kw); m = build(T); mod(m, tc); r = run(m, suite.make(pol), (v, 0), T=4 + 2.5 * T["goal"] / v, goal=(T["goal"], T["h"]), z0=T.get("z0", 0), yaw=.02 * (k - 4), x0=.03 * k, noise=1., seed=k); return c, tc, r
def sink(tc):
    m = build(terrain("flat", .9)); mod(m, tc); r = Robot(m); L = LQR(); [r.step(lambda: L.torque(r, (0, 0))) for _ in range(1600)]; return 1e3 * (RW - min(r.d.xpos[w][2] for w in r.w))
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); TC = (.006, .012, .02, .03, .045); J = [(c, tc, k, sys.argv[1]) for c in range(3) for tc in TC for k in range(10)]; R = {}
    with ProcessPoolExecutor(5) as ex:
        S = dict(zip(TC, ex.map(sink, TC)))
        for c, tc, r in ex.map(job, J, chunksize=2): R.setdefault((c, tc), []).append(r)
    O = []
    for (c, tc), L in R.items(): f = [max(r["wforce"]) for r in L]; O.append(dict(case=C[c][0], tc=tc, sink=S[tc], ok=sum(r["result"] == "成功" for r in L), med=float(np.median(f)), max=float(max(f)))); print("%-20s 站立下沉 %5.2f mm（tc %.3f） 成功 %d/10 單輪力 中位 %.0f 最大 %.0f N" % (C[c][0], S[tc], tc, O[-1]["ok"], O[-1]["med"], O[-1]["max"]))
    json.dump(O, open(os.path.join(ROOT, "results", "tire.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
