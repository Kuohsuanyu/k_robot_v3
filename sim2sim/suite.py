# sim2sim 地形測試套件：python suite.py lqr|<policy.onnx> [--robot k1_v7_arm.xml] [--n 10] [--out 名稱]
# 每個情境重複 n 次，每次隨機：起點、朝向、質量 ±2 kg、摩擦 ±10%、感測雜訊、扭力延遲 0～7.5 ms
import argparse, time
from concurrent.futures import ProcessPoolExecutor
from mjsim import *
ST = lambda rise, run, n: dict(rise=rise, run=run, n=n)
CASES = [("平地", "flat", .9, {}, 1.), ("光滑地 μ0.3", "flat", .3, {}, 1.), ("極滑地 μ0.15", "flat", .15, {}, .6), ("草地 起伏3cm", "grass", .6, dict(amp=.03), .8), ("草地 起伏6cm", "grass", .6, dict(amp=.06), .8), ("碎石塊 3cm", "rough", .8, dict(amp=.03), .8), ("碎石塊 5cm", "rough", .8, dict(amp=.05), .8)]
CASES += [("斜坡 %d° μ0.9" % a, "ramp", .9, dict(deg=a), .8) for a in (5, 10, 15, 20, 25, 30, 35, 45, 60)] + [("斜坡 45° μ1.3（止滑）", "ramp", 1.3, dict(deg=45), .8), ("斜坡 60° μ2.2（假設）", "ramp", 2.2, dict(deg=60), .8)]
CASES += [("單階 %d cm" % h, "stairs", .9, ST(h / 100, 1.0, 1), .8) for h in (2, 4, 6, 8, 10, 13, 17)]
CASES += [("緩樓梯 5cm/30cm", "stairs", .9, ST(.05, .30, 6), .7), ("緩樓梯 10cm/35cm", "stairs", .9, ST(.10, .35, 6), .7), ("樓梯 30°（17/29cm）", "stairs", .9, ST(.17, .2944, 6), .7), ("樓梯 45°（17/17cm）", "stairs", .9, ST(.17, .17, 6), .7), ("樓梯 60°（17/10cm）", "stairs", .9, ST(.17, .0981, 6), .7)]


CASES += [("下坡 %d° μ0.9" % a, "down", .9, dict(deg=a), .6) for a in (20, 30)] + [("下單階 %d cm" % h, "down", .9, ST(h / 100, 1.0, 1), .6) for h in (10, 17)] + [("下樓梯 10cm/35cm", "down", .9, ST(.10, .35, 6), .5), ("下樓梯 30°（17/29cm）", "down", .9, ST(.17, .2944, 6), .5)]

def make(ctrl):
    if ctrl == "lqr": c = LQR(); c.rg, c.kq, c.R = .1, 5., .2; return c
    from policy import Policy
    return Policy(ctrl)
def job(a):
    i, k, ctrl, rb, pay = a; nm, t, mu, kw, v = CASES[i]; rng = np.random.default_rng(1000 * i + k); T = terrain(t, mu * rng.uniform(.9, 1.1), seed=k, **kw)
    m = build(T, rb, mass_add=pay + rng.uniform(-2, 2)); c = make(ctrl); g = T["goal"]; g = g if g is not None else 6
    r = run(m, c, (v, 0), T=4 + 2.5 * g / v, goal=(g, T["h"]), z0=T.get("z0", 0), x0=rng.uniform(-.3, .3), y0=rng.uniform(-.3, .3), yaw=rng.uniform(-.08, .08), noise=1., seed=k, delay=int(rng.integers(0, 4))); return i, r


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); p = argparse.ArgumentParser(); p.add_argument("ctrl"); p.add_argument("--robot", default="k1_v7.xml"); p.add_argument("--n", type=int, default=10); p.add_argument("--out"); p.add_argument("--pay", type=float, default=0.); p.add_argument("--only"); p.add_argument("--w", type=int, default=6); a = p.parse_args(); t0 = time.time()
    J = [(i, k, a.ctrl, a.robot, a.pay) for i in range(len(CASES)) if not a.only or any(q in CASES[i][0] for q in a.only.split(",")) for k in range(a.n)]; R = {}
    with ProcessPoolExecutor(a.w) as ex:
        for i, r in ex.map(job, J, chunksize=2): R.setdefault(i, []).append(r)
    O = []
    for i, L in R.items():
        ok = [r for r in L if r["result"] == "成功"]; f = {}; [f.__setitem__(r["result"], f.get(r["result"], 0) + 1) for r in L if r["result"] != "成功"]; pk = np.max([r["peak"] for r in L], 0); rm = np.mean([r["rms"] for r in (ok or L)], 0)
        O.append(dict(case=CASES[i][0], n=len(L), ok=len(ok), fail=f, t=float(np.mean([r["t"] for r in ok])) if ok else None, x=float(np.mean([r["x"] for r in L])), z=float(np.mean([r["z"] for r in L])), peak=pk.tolist(), rms=rm.tolist(), wforce=float(np.median([max(r["wforce"]) for r in (ok or L)])), wforce_max=float(np.max([max(r["wforce"]) for r in (ok or L)]))))
        print("%-22s %2d/%d  %s 平均前進 %.1f m  扭力RMS 髖%.0f 膝%.0f 輪%.0f 峰值 %.0f/%.0f/%.0f 單輪力 中位%.0f 最大%.0f N" % (O[-1]["case"], len(ok), len(L), " ".join("%s×%d" % q for q in f.items()) or "—", O[-1]["x"], *[max(rm[j], rm[j + 3]) for j in range(3)], *[max(pk[j], pk[j + 3]) for j in range(3)], O[-1]["wforce"], O[-1]["wforce_max"]), flush=True)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True); json.dump(O, open(os.path.join(ROOT, "results", "suite_%s.json" % (a.out or "lqr")), "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("%.0f s" % (time.time() - t0))
