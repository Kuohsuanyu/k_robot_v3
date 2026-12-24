# 公開場域行走測試（MuJoCo）：python walk.py <onnx>[:blind] [--scene 街道過街A,…] [--n 10] [--pay 0] [--robot k1_v7.xml] [--out 名稱]
# 場域網格 → 沿路線切一塊 → 2.5 cm 高度格當碰撞面（由 1.5 m 高往下看，桌椅、車會變成實體障礙；牆、燈柱這類側面垂直的物體另外用灑點補上，見 upright）
import sys, os, argparse, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim2sim"))
from concurrent.futures import ProcessPoolExecutor
from mjsim import *
D = os.environ.get("K1_SCENES", "scenes_data"); HC = os.path.join(D, "hf"); CELL = .025; R_ = r"replicacad\out\apt0.npz"; B = r"bistro\out\bistro_ext.npz"
SC = {      # 名稱: (網格, 路線點, 速度, 地面摩擦)
    "街道過街A": (B, [(-22, 8), (-8.9, 0)], .6, .8), "街道過街B": (B, [(15.2, -22.3), (17.95, -16.2)], .6, .8),
    "街道車道長程": (B, [(50, -32.7), (30, -25.2), (14, -18.7), (0, -13), (-8, -8.5), (-12, -2), (-11.5, 5), (-6, 13), (0, 21)], .8, .8), "街道人行道": (B, [(-20.5, 10), (-18, 3), (-16.8, -4), (-14, -10.5)], .6, .8),
    "公寓客廳繞行": (R_, [(-1.2, 2.6), (-1.2, -1.0), (0.4, -1.1), (2.3, -1.2), (2.6, -3.2), (2.2, -4.3)], .4, .7, 0.001), "公寓上樓梯": (R_, [(2.6, -2.6), (2.75, -.4), (2.8, .6), (2.85, 3.3)], .5, .7, 0.001)}
for _n, _i, _v in (("岩岸碎石", "coast_land_rocks_04", .4), ("岩岸緩坡", "coast_rocks_02", .5), ("岩岸起伏長程", "coast_line_02", .5)):      # 路線由 slopes.py 找
    _f = os.path.join(D, "polyhaven", "out", _i + "_route.npz")
    if os.path.exists(_f): SC[_n] = (r"polyhaven\out\%s.npz" % _i, [tuple(p) for p in np.load(_f)["r"]], _v, .8)
LOOK = {}
if os.path.exists(os.path.join(HC, "auto.json")):      # auto.py 自動建的場域
    for _n, _q in json.load(open(os.path.join(HC, "auto.json"), encoding="utf-8")).items(): SC[_n] = ("", [tuple(p) for p in _q["pts"]], _q["v"], _q["mu"]); LOOK[_n] = _q["look"]
REC = None      # record.py 會換成清單，每 20 ms 存一次各部件位置
def upright(nm, Z, lo, T, top, n=6_000_000):      # 比 top 高的牆、燈柱只剩垂直側面，由上往下看會漏掉 → 在表面灑點，比原高度格高出 25 cm 以上的補成障礙
    from scipy.ndimage import distance_transform_edt
    p = np.array(SC[nm][1], float); s = np.concatenate([np.linspace(a, b, int(np.linalg.norm(b - a) / .05) + 2) for a, b in zip(p[:-1], p[1:])]); k = np.floor((s - lo) / CELL).astype(int); L = np.ones(Z.shape, bool); L[k[:, 1].clip(0, Z.shape[0] - 1), k[:, 0].clip(0, Z.shape[1] - 1)] = False; D_ = distance_transform_edt(L) * CELL
    T = T[T[..., 2].min(1) < top].astype(float); c = np.floor((T[..., :2] - lo) / CELL).astype(int); near = np.min(np.stack([D_[c[:, i, 1].clip(0, Z.shape[0] - 1), c[:, i, 0].clip(0, Z.shape[1] - 1)] for i in range(3)] + [D_[(c[..., 1].mean(1)).astype(int).clip(0, Z.shape[0] - 1), (c[..., 0].mean(1)).astype(int).clip(0, Z.shape[1] - 1)]]), 0); size = np.linalg.norm(np.ptp(T[..., :2], axis=1), axis=1); T = T[near - size < 2.]
    a = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1); rng = np.random.default_rng(0); i = np.searchsorted(np.cumsum(a) / a.sum(), rng.random(n)).clip(max=len(T) - 1); u, v = np.sqrt(rng.random(n))[:, None], rng.random(n)[:, None]; P = T[i, 0] * (1 - u) + T[i, 1] * u * (1 - v) + T[i, 2] * u * v; P = P[P[:, 2] < top]; k = np.floor((P[:, :2] - lo) / CELL + .5).astype(int); ok = (k >= 0).all(1) & (k[:, 0] < Z.shape[1]) & (k[:, 1] < Z.shape[0]); S = np.full(Z.shape, -np.inf); np.maximum.at(S, (k[ok, 1], k[ok, 0]), P[ok, 2]); m = S - Z > .25
    return np.where(m, S, Z).astype(np.float32), dict(cells=int(m.sum()), near=float(D_[m].min()) if m.any() else 9., dens=float(n / (a.sum() / CELL ** 2)))
def raster(nm, margin=2.5):
    f = os.path.join(HC, nm + ".npz")
    if os.path.exists(f): return dict(np.load(f))
    import trimesh; from scipy.ndimage import distance_transform_edt      # 只切路線附近的三角形，逐三角形光柵化（取 1.5 m 以下最高面）
    p = np.array(SC[nm][1], float); lo, hi = p.min(0) - margin, p.max(0) + margin; q = np.load(os.path.join(D, SC[nm][0])); T = q["v"][q["f"]]; T = T[(T[..., 0].max(1) > lo[0]) & (T[..., 0].min(1) < hi[0]) & (T[..., 1].max(1) > lo[1]) & (T[..., 1].min(1) < hi[1])]
    nx, ny = (np.ceil((hi - lo) / CELL)).astype(int) + 1; Z = np.full((ny, nx), -np.inf, np.float32); g0 = float(SC[nm][4]) if len(SC[nm]) > 4 else .30; top = g0 + 1.5; C = (T[..., :2] - lo) / CELL
    for t, z in zip(C, T[..., 2]):
        if z.min() > top: continue
        a, b = np.maximum(np.floor(t.min(0)).astype(int), 0), np.minimum(np.ceil(t.max(0)).astype(int), [nx - 1, ny - 1])
        if (b < a).any(): continue
        d = (t[1, 1] - t[2, 1]) * (t[0, 0] - t[2, 0]) + (t[2, 0] - t[1, 0]) * (t[0, 1] - t[2, 1])
        if abs(d) < 1e-9: continue
        X, Y = np.meshgrid(np.arange(a[0], b[0] + 1), np.arange(a[1], b[1] + 1)); u = ((t[1, 1] - t[2, 1]) * (X - t[2, 0]) + (t[2, 0] - t[1, 0]) * (Y - t[2, 1])) / d; v = ((t[2, 1] - t[0, 1]) * (X - t[2, 0]) + (t[0, 0] - t[2, 0]) * (Y - t[2, 1])) / d; w = 1 - u - v; h = u * z[0] + v * z[1] + w * z[2]
        m = (u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6) & (h < top); S = Z[a[1]:b[1] + 1, a[0]:b[0] + 1]; S[m] = np.maximum(S[m], h[m])
    bad = ~np.isfinite(Z); i = distance_transform_edt(bad, return_indices=True)[1]; Z = Z[tuple(i)]; Z, up = upright(nm, Z, lo, T, top); print(nm, '補上直立障礙', up, flush=True); os.makedirs(HC, exist_ok=True); r = dict(z=Z, lo=lo, bad=float(bad.mean())); np.savez_compressed(f, **r); return r
def model(nm, rb, pay):
    r = raster(nm); Z, lo = r["z"], r["lo"]; ny, nx = Z.shape; p = np.array(SC[nm][1], float); at = lambda x, y: Z[int((y - lo[1]) / CELL), int((x - lo[0]) / CELL)]; z0 = Z.min(); A = float(np.ptp(Z)) + 1e-3; X, Y = (nx - 1) * CELL / 2, (ny - 1) * CELL / 2
    t = dict(hf='<hfield name="hf" nrow="%d" ncol="%d" size="%.4f %.4f %.4f .2"/>' % (ny, nx, X, Y, A), data=(Z - z0) / A, floor=.8, h=0, xml='<geom type="hfield" hfield="hf" pos="%.4f %.4f %.4f" friction="%g .01 .001" rgba=".62 .60 .57 1" contype="2" conaffinity="1" condim="4"/>' % (lo[0] + X, lo[1] + Y, z0, SC[nm][3])); m = build(t, rb, mass_add=pay, floor=False); return m, p, at
def job(a):
    nm, k, ctl, rb, pay = a; from suite2 import ctrl; rng = np.random.default_rng(7000 + k); m, P, at = model(nm, rb, pay + rng.uniform(-2, 2)); c = ctrl(ctl); r = Robot(m, 1., k, int(rng.integers(0, 4))); v = SC[nm][2]
    d = np.diff(P, axis=0); L = np.r_[0, np.cumsum(np.linalg.norm(d, axis=1))]; st = P[0] + rng.uniform(-1, 1, 2) * (.05 if nm in LOOK else .2); r.reset(st[0], st[1], at(*st) + .01, math.atan2(d[0, 1], d[0, 0]) + rng.uniform(-.1, .1)); c.reset(); c.hold = False; s = 0.; tm = 0.; res = "逾時"; best = 0.; tb = 0.; pt = lambda s: np.array([np.interp(s, L, P[:, i]) for i in (0, 1)]); dev = 0.
    while tm < 8 + 2.2 * L[-1] / v:
        q = r.d.qpos[:2]
        if int(tm / DT) % 8 == 0:
            for _ in range(20):
                if np.linalg.norm(pt(s + .05) - q) < np.linalg.norm(pt(s) - q): s += .05
            g = pt(min(s + LOOK.get(nm, .9), L[-1] + .5)) - q; e = math.remainder(math.atan2(g[1], g[0]) - r.yaw(), 2 * math.pi); cmd = (v * max(.25, math.cos(e)) if abs(e) < 1.4 else 0., float(np.clip(1.6 * e, -.9, .9))); dev = max(dev, float(np.linalg.norm(pt(s) - q)))
        r.step(lambda: c.torque(r, cmd)); tm += DT
        if REC is not None and int(round(tm / DT)) % 8 == 0: REC.append(np.r_[tm, r.d.xpos[1:].ravel(), r.d.xquat[1:].ravel()])
        if s > best + .1: best, tb = s, tm
        if r.fallen() or not np.isfinite(r.d.qpos).all(): res = "跌倒"; break
        if s >= L[-1] - .3: res = "成功"; break
        if tm - tb > 12: res = "卡住"; break
    return nm, dict(result=res, t=tm, s=s, L=float(L[-1]), dev=dev, at=r.d.qpos[:2].tolist())
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); q = argparse.ArgumentParser(); q.add_argument("ctrl"); q.add_argument("--scene"); q.add_argument("--n", type=int, default=10); q.add_argument("--pay", type=float, default=0.); q.add_argument("--robot", default="k1_v7.xml"); q.add_argument("--out", default="test"); q.add_argument("--w", type=int, default=5); q.add_argument("--k0", type=int, default=0); a = q.parse_args(); t0 = time.time(); N = a.scene.split(",") if a.scene else list(SC)
    for n in N: r = raster(n); print(n, "高度格", r["z"].shape, "空洞 %.1f%%" % (100 * r["bad"]), "%.0f 秒" % (time.time() - t0), flush=True)
    R = {}
    with ProcessPoolExecutor(a.w) as ex:
        for n, r in ex.map(job, [(n, k, a.ctrl, a.robot, a.pay) for n in N for k in range(a.k0, a.k0 + a.n)]): R.setdefault(n, []).append(r)
    for n, L in R.items(): f = {}; [f.__setitem__(r["result"], f.get(r["result"], 0) + 1) for r in L]; print("%-12s %d/%d %s 路線 %.0f m 平均走 %.1f m 最大偏離 %.2f m %s" % (n, f.get("成功", 0), len(L), f, L[0]["L"], np.mean([r["s"] for r in L]), max(r["dev"] for r in L), [np.round(r["at"], 1).tolist() for r in L if r["result"] != "成功"][:4]), flush=True)
    json.dump(R, open(os.path.join(ROOT, "results", "scene_%s.json" % a.out), "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("%.0f 秒" % (time.time() - t0))
