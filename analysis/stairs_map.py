# 階梯尺寸 × 輪徑：python stairs_map.py <onnx> [--n 5] [--pay 0] [--w 5] [--out 名稱]；輪半徑用環境變數 K1_RW（公尺）改
# 幾何判準：輪子（半徑 R）要能整個停在踏面上、又不碰到下一階的稜線，踏面深度至少 sqrt(2 R h − h²)；不足時輪子會架在兩個稜線上
import sys, os, json, argparse, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim2sim"))
from concurrent.futures import ProcessPoolExecutor
from mjsim import *
RISE = [.08, .11, .14, .17, .20]; TREAD = [.17, .20, .23, .26, .29, .35, .45]; NS = 6
need = lambda R, h: math.sqrt(2 * R * h - h * h) if h <= R + 1e-9 else float("inf")
_C = {}
def job(a):
    p, h, b, k, pay = a; from suite2 import ctrl; c = _C.get(p) or _C.setdefault(p, ctrl(p)); rng = np.random.default_rng(int(1e6 * h + 1e4 * b) + k); T = terrain("stairs", .9 * rng.uniform(.9, 1.1), rise=h, run=b, n=NS); m = build(T, mass_add=pay + rng.uniform(-2, 2)); g = T["goal"]
    return h, b, run(m, c, (.6, 0), T=4 + 2.5 * g / .6, goal=(g, T["h"]), x0=rng.uniform(-.3, .3), y0=rng.uniform(-.3, .3), yaw=rng.uniform(-.08, .08), noise=1., seed=k, delay=int(rng.integers(0, 4)))
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); q = argparse.ArgumentParser(); q.add_argument("ctrl"); q.add_argument("--n", type=int, default=5); q.add_argument("--pay", type=float, default=0.); q.add_argument("--w", type=int, default=5); q.add_argument("--out", default="test"); a = q.parse_args(); t0 = time.time(); R = {}
    with ProcessPoolExecutor(a.w) as ex:
        for h, b, r in ex.map(job, [(a.ctrl, h, b, k, a.pay) for h in RISE for b in TREAD for k in range(a.n)], chunksize=2): R.setdefault((h, b), []).append(r)
    print("輪半徑 %.0f mm、載重 %g kg、每格 %d 次；* 表示踏面小於幾何需求\n階高\\踏面(cm)" % (RW * 1000, a.pay, a.n) + "".join("%7.0f" % (b * 100) for b in TREAD) + "   幾何需求")
    for h in RISE: print("%8.0f     " % (h * 100) + "".join("%6s%s" % ("%d/%d" % (sum(r["result"] == "成功" for r in R[h, b]), a.n), "*" if b < need(RW, h) else " ") for b in TREAD) + "%9.1f" % (100 * need(RW, h)))
    json.dump([dict(rise=h, tread=b, n=a.n, ok=sum(r["result"] == "成功" for r in L), fall=sum(r["result"] == "跌倒" for r in L), need=need(RW, h), peak=np.max([r["peak"] for r in L], 0).tolist()) for (h, b), L in R.items()], open(os.path.join(ROOT, "results", "stairs_%s.json" % a.out), "w", encoding="utf-8"), indent=1); print("%.0f 秒" % (time.time() - t0))
