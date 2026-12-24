# 比對 RTX 光達命中點與場景參考點雲。（MuJoCo 環境） 執行
import os, sys, json; import numpy as np; from scipy.spatial import cKDTree; sys.stdout.reconfigure(encoding="utf-8"); O = os.environ.get("K1_LIDAR_DATA", "lidar_data")
Z = np.load(os.path.join(O, "rtx_lidar.npz")); T = cKDTree(np.load(os.path.join(O, "room_points.npz"))["p"].astype(float)); R = []
import open3d as o3d; sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(o3d.io.read_triangle_mesh(os.path.join(O, "room_physx.ply"))))
for i, h in enumerate(np.split(Z["h"], np.cumsum(Z["n"])[:-1])):
    bk = abs(h[:, 2] + .015) < 2e-3; e = T.query(h[~bk])[0]; d = h - Z["o"][i]; t = sc.cast_rays(o3d.core.Tensor(np.c_[np.repeat(Z["o"][i][None], len(h), 0), d / np.linalg.norm(d, axis=1, keepdims=True)].astype(np.float32)))["t_hit"].numpy(); g = np.isfinite(t); r = abs(np.linalg.norm(d, axis=1) - t)[g]
    R.append(dict(n=len(h), p50=float(1e3 * np.median(e)), p95=float(1e3 * np.percentile(e, 95)), ray_p50=float(1e3 * np.median(r)), ray_p99=float(1e3 * np.percentile(r, 99)))); print("位置%d 命中 %d 點，對原始點雲 中位 %.1f mm、95%% %.1f mm；和網格精確求交相差 中位 %.3f mm、99%% %.2f mm" % (i, len(h), R[-1]["p50"], R[-1]["p95"], R[-1]["ray_p50"], R[-1]["ray_p99"]))
json.dump(R, open(os.path.join(O, "rtx_lidar.json"), "w"), indent=1)
