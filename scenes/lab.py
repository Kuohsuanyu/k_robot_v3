# 影片用：在 MuJoCo 錄「實驗場」動作（含地形幾何、遙控狀態）→ rec\lab_<名稱>.npz。python lab.py <onnx> [只錄哪些,…]
# 遙控片段走完整控制鏈（封包→解碼→仲裁→策略）；訓練對照片段是同一批地形、換不同階段的策略
import sys, os; sys.stdout.reconfigure(encoding="utf-8"); H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "sim2sim"))
from concurrent.futures import ProcessPoolExecutor
from mjsim import *
import teleop_test as TT, suite2 as S2
OUT = os.path.join(os.environ.get("K1_SCENES", "scenes_data"), "rec"); TR = os.path.join(ROOT, "train", "runs")


def geoms(m):      # 世界座標的固定幾何：方塊、圓柱、高度場
    B, C, V, F, n = [], [], [], [], 0; d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    for g in range(m.ngeom):
        if m.geom_bodyid[g]: continue
        t, p, R, s = m.geom_type[g], d.geom_xpos[g], d.geom_xmat[g], m.geom_size[g]
        if t == 6: B.append(np.r_[p, R, s])
        if t == 5: C.append(np.r_[p, R, s])
        if t == 1:
            h = m.geom_dataid[g]; r, c = m.hfield_nrow[h], m.hfield_ncol[h]; a = m.hfield_adr[h]; Z = m.hfield_data[a:a + r * c].reshape(r, c) * m.hfield_size[h][2]; X, Y = np.meshgrid(np.linspace(-1, 1, c) * m.hfield_size[h][0], np.linspace(-1, 1, r) * m.hfield_size[h][1]); V.append(np.c_[X.ravel(), Y.ravel(), Z.ravel()] + p); i = np.arange((r - 1) * c).reshape(r - 1, c)[:, :-1].ravel(); F.append(np.c_[i, i + 1, i + c + 1, i + c] + n); n += r * c
    z = lambda L, k: np.array(L, float) if L else np.zeros((0, k)); return dict(boxes=z(B, 15), cyls=z(C, 15), hv=np.concatenate(V).astype(np.float32) if V else np.zeros((0, 3)), hf=np.concatenate(F).astype(np.int32) if F else np.zeros((0, 4), int))


def sensed(r):      # 策略實際使用的前方地形取樣點（117 點，世界座標）
    from policy import GX, GY, Policy
    y = r.yaw(); c, s = math.cos(y), math.sin(y); p = r.d.qpos[:3]; return np.c_[p[0] + c * GX - s * GY, p[1] + s * GX + c * GY, p[2] - .70 - Policy.heights(None, r)]


def play(m, ctl, cmd, T, **k):      # 每 20 ms 存一次
    R = []; r = k.pop("robot", None) or Robot(m, 0., 0, 1); hs = k.pop("hs", None); run(m, ctl, cmd, T=T, robot=r, frames=(lambda r: (R.append(np.r_[r.d.xpos[1:].ravel(), r.d.xquat[1:].ravel()]), hs is not None and hs.append(sensed(r))), 8), **k); A = np.array(R); n = m.nbody - 1; return A[:, :3 * n].reshape(-1, n, 3), A[:, 3 * n:].reshape(-1, n, 4), [m.body(i + 1).name for i in range(n)]


def tele(nm, ter, sc, T, onnx, yaw=0.):
    from policy2 import Policy2
    hs = []; rng = np.random.default_rng(5); t = ter(.9); m = build(t); C = TT.Ctl(Policy2(onnx), sc, rng); P, Q, names = play(m, C, (0, 0), T, z0=t.get("z0", 0), yaw=yaw, hs=hs); L = C.L[:len(P)]; n = len(L); S = [sc(l[0]) for l in L]; g = lambda e, k, d: float(e.get(k, d))
    np.savez_compressed(os.path.join(OUT, "lab_%s.npz" % nm), t=np.array([l[0] for l in L]), p=P[:n], q=Q[:n], hs=np.array(hs[:n], np.float32), names=names, rw=RW, robot="k1_v7.xml", scene="lab", mode=[l[1] for l in L], cmd=np.array([l[2:4] for l in L]), vel=np.array([l[4] for l in L]), stick=np.array([[g(e, "vx", 0), g(e, "wz", 0), g(e, "mode", 1), g(e, "link", 1), g(e, "es", 0), e.get("nav", 1) is not None] for e in S], float), ev=np.array(["%.3f|%s|%s|%s" % tuple(e) for e in C.p.a.events]), **geoms(m)); print(nm, "%.1f 秒" % (n * .02), C.p.a.events, flush=True)


rnd = np.random.default_rng(11).uniform(-1, 1, (60, 2))
TELE = dict(
    edge=(TT.EDGE, lambda t: dict(vx=-1.) if 7.2 <= t < 9.2 else {}, 11.),
    link=(TT.flat, lambda t: dict(link=False) if 4 <= t < 7 else dict(vx=.7) if 8 <= t < 10 else {}, 11.5),
    stairs=(lambda mu: terrain("stairs", mu, rise=.10, run=.35, n=8), lambda t: dict(vx=-.5) if 6 <= t < 9 else {}, 10.5),
    ramp=(lambda mu: terrain("ramp", mu, deg=20, L=6.), lambda t: dict(mode=-1) if t >= 6.5 else {}, 10.),
    down=(lambda mu: terrain("down", mu, deg=15, L=8.), lambda t: dict(mode=-1) if t >= 6.5 else {}, 10.),
    rand=(TT.flat, lambda t: dict(vx=rnd[int(t / .45) % 60, 0], wz=rnd[int(t / .45) % 60, 1]) if t >= 2 else {}, 12.),
    kill=(TT.flat, lambda t: dict(es=True) if t >= 4 else {}, 6.))
# 一般片段：地形, 指令(t)→(vx, wz[, h]), 秒數, 選項
T_ = lambda nm, **k: (lambda: terrain(nm, .9, seed=3, **k)); X_ = lambda nm, **k: (lambda: S2.extra(nm, .9, 3, k)); GO = lambda v: (lambda t: (v if t > .6 else 0., 0.))
GEN = dict(hero=(T_("flat"), lambda t: (0., .5 if 1 < t < 9 else 0., .45 + .06 * math.sin(max(0, t - 1) * 1.2)), 11., {}), ramp30=(T_("ramp", deg=30), GO(.7), 9., {}), rock=(X_("rock", h=.12), GO(.6), 9., {}), rail=(X_("rail", h=.10, w=.10, n=3, gap=1.2), GO(.6), 9., {}), wave=(X_("wave", amp=.30, L=1.6), GO(.7), 9., {}),
    steps=(T_("stairs", rise=.15, run=.30, n=6), GO(.6), 11., {}), blind=(T_("stairs", rise=.10, run=.35, n=6), GO(.6), 11., dict(blind=True)), push=(T_("flat"), GO(.5), 7., dict(push=(3., (0, 200, 0), .2))), load=(T_("ramp", deg=20), GO(.6), 10., dict(pay=10.)))
def gen(nm, ter, cmd, T, o, onnx):
    from policy2 import Policy2
    hs = []; t = ter(); m = build(t, mass_add=o.get("pay", 0.)); P, Q, names = play(m, Policy2(onnx + (":blind" if o.get("blind") else "")), cmd, T, z0=t.get("z0", 0), push=o.get("push"), hs=hs); n = len(P); np.savez_compressed(os.path.join(OUT, "lab_%s.npz" % nm), t=np.arange(n) * .02, p=P, q=Q, hs=np.array(hs, np.float32), names=names, rw=RW, robot="k1_v7.xml", scene="lab", cmd=np.array([cmd(i * .02)[:2] for i in range(n)]), **geoms(m)); print(nm, "%.1f 秒，走到 x=%.1f y=%.1f" % (n * .02, *P[-1, 0, :2]), flush=True)


# 訓練對照：48 格地形 × 3 個階段
AR = [("flat", {}), ("grass", dict(amp=.05)), ("rough", dict(amp=.05)), ("ramp", dict(deg=20)), ("ramp", dict(deg=30)), ("stairs", dict(rise=.10, run=.35, n=6)), ("stairs", dict(rise=.15, run=.30, n=6)), ("rock", dict(h=.10)), ("rail", dict(h=.08, w=.10, n=3, gap=1.2)), ("wave", dict(amp=.30, L=1.6)), ("down", dict(deg=20)), ("down", dict(rise=.10, run=.35, n=6))]
def tile(a):
    i, k, onnx = a; nm, kw = AR[i]; t = terrain(nm, .9, seed=k, **kw) if nm in ("flat", "grass", "rough", "ramp", "stairs", "down") else S2.extra(nm, .9, k, kw); m = build(t); rng = np.random.default_rng(100 * i + k); c = S2.ctrl(onnx); P, Q, names = play(m, c, lambda t: (.6 if t > .4 else 0., 0.), 9., z0=t.get("z0", 0), x0=rng.uniform(-.3, .3), y0=rng.uniform(-.3, .3), yaw=rng.uniform(-.1, .1), robot=Robot(m, 1., k, 1)); n = 450
    if len(P) < n: P = np.concatenate([P, np.repeat(P[-1:], n - len(P), 0)]); Q = np.concatenate([Q, np.repeat(Q[-1:], n - len(Q), 0)])
    return i, k, P[:n], Q[:n], names, geoms(m)


if __name__ == "__main__":
    onnx = os.path.abspath(sys.argv[1]); only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    for nm, (ter, sc, T) in TELE.items():
        if not only or nm in only: tele(nm, ter, sc, T, onnx)
    for nm, (ter, cmd, T, o) in GEN.items():
        if not only or nm in only: gen(nm, ter, cmd, T, o, onnx)
    st = {"arena0": os.path.join(TR, "s1", "model_0.onnx"), "arena1": os.path.join(TR, "s1", "model_200.onnx"), "arena2": onnx}
    for nm, f in st.items():
        if only and nm not in only: continue
        with ProcessPoolExecutor(6) as ex: R = list(ex.map(tile, [(i, k, f) for i in range(len(AR)) for k in range(4)]))
        G = [dict(i=i, k=k, **g) for i, k, _, _, _, g in R] if nm == "arena0" else None; np.savez_compressed(os.path.join(OUT, "lab_%s.npz" % nm), t=np.arange(450) * .02, P=np.array([r[2] for r in R], np.float32), Q=np.array([r[3] for r in R], np.float32), names=R[0][4], rw=RW, robot="k1_v7.xml", scene="arena", ij=np.array([r[:2] for r in R]))
        if G: import pickle; pickle.dump(G, open(os.path.join(OUT, "lab_arena_geo.pkl"), "wb"))
        up = [P[-1, 0, 2] - max(P[-1, 3, 2], P[-1, 6, 2]) > .2 for _, _, P, _, _, _ in R]; print(nm, "還站著 %d/%d" % (sum(up), len(up)), "平均前進 %.1f m" % np.mean([r[2][-1, 0, 0] - r[2][0, 0, 0] for r in R]), flush=True)
