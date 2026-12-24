# 自然地形的坡度與起伏統計＋可走路線：python slopes.py <場域.npz> <輸出前綴>；只用 CPU
# 坡度：0.5 m 平滑後的表面；起伏：原表面減平滑面的 0.5 m 範圍高差。路線：起點到終點避開超過限制的地方
import sys, numpy as np, open3d as o3d, cv2, heapq
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter, distance_transform_edt as edt
sys.stdout.reconfigure(encoding="utf-8"); q = np.load(sys.argv[1]); V, F = q["v"], q["f"]; out = sys.argv[2]; C = .05; lo, hi = V.min(0), V.max(0); nx, ny = ((hi - lo)[:2] / C).astype(int); sc = o3d.t.geometry.RaycastingScene(nthreads=4); sc.add_triangles(o3d.core.Tensor(V), o3d.core.Tensor(F.astype(np.uint32)))
X, Y = np.meshgrid(lo[0] + (np.arange(nx) + .5) * C, lo[1] + (np.arange(ny) + .5) * C); r = np.stack([X, Y, 0 * X + hi[2] + 1, 0 * X, 0 * X, 0 * X - 1], -1).astype(np.float32); t = sc.cast_rays(o3d.core.Tensor(r), nthreads=4)["t_hit"].numpy(); Z = hi[2] + 1 - t; ok = np.isfinite(Z); Z = np.where(ok, Z, 0); i = edt(~ok, return_indices=True)[1]; Zf = Z[tuple(i)]
S = gaussian_filter(Zf, .25 / C); gy, gx = np.gradient(S, C); sl = np.degrees(np.arctan(np.hypot(gx, gy))); k = int(.5 / C); D = Zf - S; ro = maximum_filter(D, k) - minimum_filter(D, k); inn = edt(ok) * C > .8
print("範圍 %.1f×%.1f m、高差 %.2f m；坡度 中位 %.0f°、90%% %.0f°；50 cm 內起伏 中位 %.1f、90%% %.1f cm" % (nx * C, ny * C, np.ptp(Z[ok]), np.median(sl[inn]), np.percentile(sl[inn], 90), 100 * np.median(ro[inn]), 100 * np.percentile(ro[inn], 90)))
# 四分之一解析度找路：代價偏好有起伏但不超過上限（坡 28°、起伏 18 cm）
s = 4; sl_, ro_, in_ = sl[::s, ::s], ro[::s, ::s], inn[::s, ::s]; free = in_ & (sl_ < 28) & (ro_ < .18); free &= edt(free) * C * s > .35; h, w = free.shape
lab = cv2.connectedComponents(free.astype(np.uint8))[1]; n = np.bincount(lab.ravel()); n[0] = 0; b = lab == n.argmax(); P = np.argwhere(b)
def dij(a):
    d = np.full((h, w), np.inf); d[a] = 0; pv = {}; Q = [(0., a)]
    while Q:
        c, p = heapq.heappop(Q)
        if c > d[p]: continue
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            u = (p[0] + dy, p[1] + dx)
            if 0 <= u[0] < h and 0 <= u[1] < w and b[u]:
                e = c + np.hypot(dy, dx) * (1 + 1.5 * (sl_[u] / 28) ** 2 + 1.5 * (ro_[u] / .18) ** 2)
                if e < d[u]: d[u] = e; pv[u] = p; heapq.heappush(Q, (e, u))
    return d, pv
d, _ = dij(tuple(P[0])); d[~np.isfinite(d)] = -1; a = np.unravel_index(d.argmax(), d.shape); d, pv = dij(a); d[~np.isfinite(d)] = -1; e = np.unravel_index(d.argmax(), d.shape); L = [e]
while L[-1] != a: L.append(pv[L[-1]])
L = np.array(L[::-1])[:, ::-1] * s * C + lo[:2] + C / 2; K = max(1, int(1.2 / (s * C))); R = np.vstack([L[::K], L[-1:]]); G = np.linalg.norm(np.diff(R, axis=0), axis=1).sum(); ii = ((L - lo[:2]) / C).astype(int); on = (ii[:, 1], ii[:, 0])
print("路線 %.0f m、沿線最大坡度 %.0f°、最大起伏 %.0f cm" % (G, sl[on].max(), 100 * ro[on].max())); print("點", [tuple(round(float(v), 2) for v in p) for p in R])
c = cv2.applyColorMap(np.clip(sl * 6, 0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS); c[~ok] = 0; [cv2.line(c, tuple(int(v) for v in (p - lo[:2]) / C), tuple(int(v) for v in (u - lo[:2]) / C), (255, 255, 255), 3) for p, u in zip(R[:-1], R[1:])]; c = c[::-1]; f = 900 / max(c.shape); cv2.imencode(".png", cv2.resize(c, None, fx=f, fy=f, interpolation=cv2.INTER_AREA))[1].tofile(out + ".png"); np.savez(out + "_route.npz", r=R, g0=float(np.median(S[on])))
# 給 walk.py 用的 2.5 cm 碰撞高度格（只切路線附近）
if len(sys.argv) > 3:
    import os; H = os.path.join(os.environ.get("K1_SCENES", "scenes_data"), "hf"); os.makedirs(H, exist_ok=True); c = .025; a, b = np.maximum(R.min(0) - 2.5, lo[:2] + .05), np.minimum(R.max(0) + 2.5, hi[:2] - .05); m, n = ((b - a) / c).astype(int) + 1; X, Y = np.meshgrid(a[0] + np.arange(m) * c, a[1] + np.arange(n) * c); r = np.stack([X, Y, 0 * X + hi[2] + 1, 0 * X, 0 * X, 0 * X - 1], -1).astype(np.float32); z = hi[2] + 1 - sc.cast_rays(o3d.core.Tensor(r), nthreads=4)["t_hit"].numpy(); bad = ~np.isfinite(z); z = np.where(bad, 0, z)[tuple(edt(bad, return_indices=True)[1])]; np.savez_compressed(os.path.join(H, sys.argv[3] + ".npz"), z=z.astype(np.float32), lo=a, bad=float(bad.mean())); print("高度格", z.shape)
