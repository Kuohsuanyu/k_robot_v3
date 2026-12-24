# 大量場域自動建檔：python auto.py [--w 4]　→ hf\<名稱>.npz（2.5 cm 高度格）＋ hf\auto.json（自動找的路線），walk.py 會自動讀進來
# 公開：ReplicaCAD（CC BY 4.0）17 種格局／擺設
import os, sys, json, math, heapq, time, argparse
import numpy as np
from scipy import ndimage as ndi
from concurrent.futures import ProcessPoolExecutor
D = os.environ.get("K1_SCENES", "scenes_data"); R = os.path.join(D, "replicacad"); HC = os.path.join(D, "hf"); CELL = .025; CLR = .37      # 機器人全寬 58 cm，路線中心離障礙至少 37 cm
JOBS = [("公寓擺設%d" % i, "apt_%d" % i) for i in range(1, 6)] + [("住宅%s-%02d" % ("ABCD"[s], k), "v3_sc%d_staging_%02d" % (s, k)) for s in range(4) for k in (2, 9, 16)]


def mesh(cfg):
    import trimesh
    j = json.load(open(os.path.join(R, "configs", "scenes", cfg + ".scene_instance.json"))); T = []
    def add(p, Q=np.eye(3), t=np.zeros(3)): m = trimesh.load(p, force="mesh", process=False); T.append((m.vertices @ Q.T + t)[m.faces])
    add(os.path.join(R, "stages", os.path.basename(j["stage_instance"]["template_name"]) + ".glb"))
    for o in j["object_instances"]:
        b = "objects/" + os.path.basename(o["template_name"]); c = os.path.join(R, "configs", b + ".object_config.json"); p = os.path.join(R, b + ".glb"); com = np.zeros(3)
        if os.path.exists(c): q = json.load(open(c)); p = os.path.normpath(os.path.join(os.path.dirname(c), q.get("render_asset", p))); com = np.array(q.get("COM", [0, 0, 0]), float)
        if not os.path.exists(p): print("缺", cfg, p, flush=True); continue
        w, x, y, z = o["rotation"]; Q = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]); t = np.array(o["translation"], float); add(p, Q, t - Q @ com if o.get("translation_origin", "COM").upper() == "COM" else t)
    T = np.concatenate(T); return np.stack([T[..., 0], -T[..., 2], T[..., 1]], -1)


def heights(T, floor=0., n=9_000_000):      # 在表面灑點，每格取地面上 1.4 m 以下的最高點。直立的牆也會被點到
    T = T[(T[..., 2].min(1) < floor + 1.4) & (T[..., 2].max(1) > floor - .5)]; rng = np.random.default_rng(0); a = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1); i = np.searchsorted(np.cumsum(a) / a.sum(), rng.random(n)).clip(max=len(T) - 1); u, v = np.sqrt(rng.random(n))[:, None], rng.random(n)[:, None]
    P = T[i, 0] * (1 - u) + T[i, 1] * u * (1 - v) + T[i, 2] * u * v; P = np.r_[P, T.reshape(-1, 3)]; P = P[(P[:, 2] < floor + 1.4) & (P[:, 2] > floor - .5)]; lo = P[:, :2].min(0); k = np.floor((P[:, :2] - lo) / CELL).astype(int); nx, ny = k.max(0) + 1
    Z = np.full((ny, nx), -np.inf); np.maximum.at(Z, (k[:, 1], k[:, 0]), P[:, 2]); return Z, lo


def plan(ok, D_):      # 最寬鬆的長路線：最大連通區內反覆找最遠的兩點
    lab, n = ndi.label(ok, np.ones((3, 3))); ok = lab == 1 + int(np.argmax(ndi.sum(ok, lab, range(1, n + 1))))
    def dij(src):
        G = np.full(ok.shape, np.inf); P = {}; G[src] = 0; q = [(0., src)]
        while q:
            d, u = heapq.heappop(q)
            if d > G[u]: continue
            for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                v = (u[0] + dy, u[1] + dx)
                if 0 <= v[0] < ok.shape[0] and 0 <= v[1] < ok.shape[1] and ok[v]:
                    w = d + math.hypot(dx, dy) * CELL * (1 + 6 * max(0, .60 - D_[v]))
                    if w < G[v] - 1e-9: G[v] = w; P[v] = u; heapq.heappush(q, (w, v))
        return G, P
    a = tuple(int(v) for v in np.argwhere(ok)[0])
    for _ in range(3): G, P = dij(a); b = tuple(int(v) for v in np.unravel_index(np.argmax(np.where(np.isfinite(G), G, -1)), G.shape)); L = [b]; [L.append(P[L[-1]]) for _ in iter(lambda: L[-1] != a, False)]; a0, a = a, b
    return np.array(L)[:, ::-1]


def job(q):
    nm, cfg = q; t0 = time.time(); f = os.path.join(HC, nm + ".npz")
    Z, lo = heights(mesh(cfg)); bd = ~np.isfinite(Z); bad = float(bd.mean()); s = Z[~bd]; h, e = np.histogram(s[abs(s) < .3], 120); fl = float(e[np.argmax(h)] + .0025); Z = Z[tuple(ndi.distance_transform_edt(bd, return_distances=False, return_indices=True))]
    flat = abs(Z - fl) < .04; flat[[0, -1]] = False; flat[:, [0, -1]] = False; D_ = ndi.distance_transform_edt(flat) * CELL; L = plan(D_ > CLR, D_); p = lo + (L + .5) * CELL; p = np.c_[ndi.gaussian_filter1d(p[:, 0], 5, mode="nearest"), ndi.gaussian_filter1d(p[:, 1], 5, mode="nearest")]; k = ((p - lo) / CELL).astype(int); w = float(2 * D_[k[:, 1], k[:, 0]].min()); p = np.r_[p[::8], p[-1:]]; v = .45
    np.savez_compressed(f, z=Z.astype(np.float32), lo=np.asarray(lo, float), bad=bad); n = float(np.hypot(*np.diff(p, axis=0).T).sum()); return nm, dict(pts=p.round(3).tolist(), v=v, mu=.7, look=.45, length=n, narrow=w, sec=time.time() - t0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); a = argparse.ArgumentParser(); a.add_argument("--w", type=int, default=4); a = a.parse_args(); O = {}
    with ProcessPoolExecutor(a.w) as ex:
        for nm, r in ex.map(job, JOBS): O[nm] = r; print("%-12s 路線 %.1f m 最窄 %.2f m ｜%.0f 秒" % (nm, r["length"], r["narrow"], r["sec"]), flush=True)
    json.dump(O, open(os.path.join(HC, "auto.json"), "w", encoding="utf-8"), ensure_ascii=False)
