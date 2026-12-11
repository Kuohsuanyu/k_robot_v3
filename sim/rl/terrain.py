"""地形場產生器 (MuJoCo 高度場 hfield + 摩擦方塊 + 停靠站架)。

版面: 每一「列」一種地形 (沿 y), 每一「欄」一個難度等級 (沿 x, 0 = 最簡單)。
每格 TILE × TILE m, 機器人從格子中心出生 (中心有 1.5 m 平台), 往外走會遇到該格地形。

    列 (ROWS)        難度 0 → 5
    flat            平地 (最高等級加 ±1 cm 起伏)
    slope_up        先上坡再下坡 (環形山脊, 格子邊緣回到 0 → 格子之間沒有懸崖) 4° → 20°
    slope_down      下坡 (中心高、往外降低到 0) 4° → 20°
    gravel_s        小碎石 Ø 5–8 cm,   高 0.5 → 2.5 cm
    gravel_m        中碎石 Ø 10–16 cm, 高 1 → 5 cm
    gravel_l        大碎石 Ø 20–35 cm, 高 2 → 10 cm
    rough           不規則起伏 (波長約 1 m), 振幅 2 → 20 cm
    stairs_up       先上樓梯再下樓梯 (環形), 級高 2 → 10 cm, 級深 0.6 m
    stairs_down     下樓梯 (中心高、往外降到 0), 級高 2 → 20 cm
    friction        摩擦棋盤 (1.25 m 方格, 低 μ 與 μ 1.0 交錯 → 會遇到單輪打滑), μ 0.8 → 0.1
    dock            停靠站架 (平地 + 站架, 從坐在站架上起步)

高度場只能有一個摩擦係數, 所以摩擦列用獨立方塊 (高度場在那一列挖低 10 cm, 方塊頂面 = 0)。
"""
import math

import numpy as np

TILE = 8.0                    # m
RES = 0.03                    # m / 格
N_LEVEL = 6
ROWS = ["flat", "slope_up", "slope_down", "gravel_s", "gravel_m", "gravel_l", "rough",
        "stairs_up", "stairs_down", "friction", "dock"]
ROW_NAME = dict(flat="平地", slope_up="上坡", slope_down="下坡", gravel_s="小碎石", gravel_m="中碎石",
                gravel_l="大碎石", rough="不規則起伏", stairs_up="上樓梯", stairs_down="下樓梯",
                friction="低摩擦棋盤", dock="停靠站架")
Z_BASE = 0.10                 # 高度場 data 0 對應 z = −Z_BASE (挖洞 / 摩擦列)
Z_RANGE = 2.0                 # 高度場總高度範圍 (m)
PLATFORM = 0.75               # 中心平台半寬 (m)
FRIC_MU = [0.8, 0.6, 0.45, 0.3, 0.2, 0.1]
FRIC_SQ = 1.25                # 摩擦棋盤方格邊長
GRAVEL = dict(gravel_s=((0.025, 0.04), 0.005, 0.025),     # (半徑範圍, 最低高, 最高高)
              gravel_m=((0.05, 0.08), 0.01, 0.05),
              gravel_l=((0.10, 0.175), 0.02, 0.10))


def level_value(row, lvl):
    """每一格的難度參數 (給說明 / 評估表用)"""
    f = lvl / (N_LEVEL - 1)
    if row in ("slope_up", "slope_down"):
        return 4 + 16 * f, "°"
    if row in GRAVEL:
        _, h0, h1 = GRAVEL[row]
        return round(100 * (h0 + (h1 - h0) * f), 1), "cm"
    if row == "rough":
        return round(2 + 18 * f, 1), "cm"
    if row == "stairs_up":
        return round(2 + 8 * f, 1), "cm"
    if row == "stairs_down":
        return round(2 + 18 * f, 1), "cm"
    if row == "friction":
        return FRIC_MU[lvl], "μ"
    if row == "flat":
        return (0.0 if lvl < N_LEVEL - 1 else 1.0), "cm"
    return 0, ""


class Terrain:
    def __init__(self, seed=0, rows=ROWS):
        self.rows = list(rows)
        self.rng = np.random.default_rng(seed)
        self.n = int(round(TILE / RES))
        self.nx, self.ny = N_LEVEL * self.n, len(self.rows) * self.n
        self.H = np.zeros((self.ny, self.nx), np.float32)      # 物理高度 (m), [列 y, 欄 x]
        self.boxes = []                                        # 摩擦方塊 (cx, cy, hx, hy, μ)
        self.docks = []                                        # 站架原點 (x, y)
        for r, row in enumerate(self.rows):
            for c in range(N_LEVEL):
                self._tile(r, c, row)
        self.size = (self.nx * RES, self.ny * RES)

    # ---------------------------------------------------------------- 單格
    def _tile(self, r, c, row):
        n = self.n
        f = c / (N_LEVEL - 1)
        u = (np.arange(n) + 0.5) * RES - TILE / 2            # 格內座標 (中心 0)
        X, Y = np.meshgrid(u, u)
        dist = np.maximum(np.abs(X), np.abs(Y))              # 方形金字塔
        out = np.maximum(dist - PLATFORM, 0.0)
        L = TILE / 2 - PLATFORM                              # 平台邊到格子邊
        ridge = np.minimum(out, L - out).clip(0)            # 環形山脊: 0 → 頂 → 0
        taper = np.clip((TILE / 2 - dist) / 0.5, 0, 1)       # 邊緣 0.5 m 淡出
        h = np.zeros((n, n), np.float32)
        rng = self.rng
        if row == "flat":
            if c == N_LEVEL - 1:
                h = 0.01 * self._smooth_noise(n, 0.5) * taper
        elif row in ("slope_up", "slope_down"):
            ang = math.radians(4 + 16 * f)
            h = np.tan(ang) * (ridge if row == "slope_up" else (L - out))
        elif row in GRAVEL:
            (r0, r1), h0, h1 = GRAVEL[row]
            hmax = h0 + (h1 - h0) * f
            h = self._gravel(n, r0, r1, hmax)
            h[dist < PLATFORM * 0.6] = 0.0                   # 出生點留一小塊平地
        elif row == "rough":
            h = (0.02 + 0.18 * f) * self._smooth_noise(n, 1.0)
            h = (h - h[dist < PLATFORM].mean()) * taper
        elif row in ("stairs_up", "stairs_down"):
            rise = 0.02 + (0.08 if row == "stairs_up" else 0.18) * f     # 上 2–10 cm (兩輪滾 + 腿配合, 不跳); 下 2–20 cm
            tread = 0.6
            nst = int(L / 2 // tread)                         # 山脊單邊級數
            if row == "stairs_up":
                k_up = np.ceil(out / tread)                   # 往外第幾級
                k_dn = np.ceil((L - out) / tread)
                h = rise * np.minimum(np.minimum(k_up, k_dn), nst)
            else:
                h = rise * np.floor((L - out) / tread + 1e-6)          # 邊緣 = 0
            h = h.astype(np.float32)
        elif row == "friction":
            h[:] = -Z_BASE                                   # 挖低, 由方塊當地面
            cx0, cy0 = (c + 0.5) * TILE, (r + 0.5) * TILE
            k = int(round(TILE / FRIC_SQ))
            for i in range(k):
                for j in range(k):
                    mu = FRIC_MU[c] if (i + j) % 2 == 0 else 1.0
                    if abs(i - (k - 1) / 2) < 0.6 and abs(j - (k - 1) / 2) < 0.6:
                        mu = FRIC_MU[c]                      # 出生方格 = 低摩擦
                    x = cx0 + (i - (k - 1) / 2) * FRIC_SQ
                    y = cy0 + (j - (k - 1) / 2) * FRIC_SQ
                    self.boxes.append((x, y, FRIC_SQ / 2, FRIC_SQ / 2, mu))
        elif row == "dock":
            self.docks.append(((c + 0.5) * TILE - 1.0, (r + 0.5) * TILE))
        self.H[r * n:(r + 1) * n, c * n:(c + 1) * n] = h

    def _gravel(self, n, r0, r1, hmax):
        """隨機碎石: 半橢球石塊, 覆蓋率約 60 %, 互相堆疊取最大值"""
        rng = self.rng
        h = np.zeros((n, n), np.float32)
        area = (n * RES) ** 2
        k = int(0.6 * area / (math.pi * ((r0 + r1) / 2) ** 2))
        for _ in range(k):
            rr = rng.uniform(r0, r1)
            hh = rng.uniform(0.4, 1.0) * hmax
            cx, cy = rng.uniform(0, n * RES, 2)
            i0, i1 = max(0, int((cy - rr) / RES)), min(n, int((cy + rr) / RES) + 2)
            j0, j1 = max(0, int((cx - rr) / RES)), min(n, int((cx + rr) / RES) + 2)
            yy = (np.arange(i0, i1) + 0.5) * RES - cy
            xx = (np.arange(j0, j1) + 0.5) * RES - cx
            d2 = (xx[None, :] ** 2 + yy[:, None] ** 2) / rr ** 2
            cap = hh * np.sqrt(np.clip(1 - d2, 0, 1))
            h[i0:i1, j0:j1] = np.maximum(h[i0:i1, j0:j1], cap)
        return h

    def _smooth_noise(self, n, wavelength):
        """平滑雜訊 (−1..1): 粗網格隨機值雙線性內插"""
        m = max(2, int(round(n * RES / wavelength)) + 2)
        g = self.rng.uniform(-1, 1, (m, m))
        t = np.linspace(0, m - 1.001, n)
        i = t.astype(int)
        a = t - i
        rows = g[i] * (1 - a)[:, None] + g[i + 1] * a[:, None]
        return (rows[:, i] * (1 - a)[None, :] + rows[:, i + 1] * a[None, :]).astype(np.float32)

    # ---------------------------------------------------------------- 查詢
    def tile_center(self, row, lvl):
        r = self.rows.index(row)
        return (lvl + 0.5) * TILE, (r + 0.5) * TILE

    def row_at(self, x, y):
        r = int(y // TILE)
        return self.rows[r] if 0 <= r < len(self.rows) else None

    def height(self, x, y):
        """地面高度 (雙線性); 摩擦列回傳方塊頂 0; 場外回傳 −Z_BASE"""
        if not (0 <= x < self.size[0] and 0 <= y < self.size[1]):
            return -Z_BASE
        if self.row_at(x, y) == "friction":
            return 0.0
        fx, fy = x / RES - 0.5, y / RES - 0.5
        j, i = int(np.clip(fx, 0, self.nx - 2)), int(np.clip(fy, 0, self.ny - 2))
        a, b = np.clip(fx - j, 0, 1), np.clip(fy - i, 0, 1)
        H = self.H
        return float((H[i, j] * (1 - a) + H[i, j + 1] * a) * (1 - b) + (H[i + 1, j] * (1 - a) + H[i + 1, j + 1] * a) * b)

    # ---------------------------------------------------------------- MuJoCo
    def xml(self, xml, dock_geoms_fn=None):
        """把高度場 / 摩擦方塊 / 站架注入場景 XML; 地板移到 −Z_BASE (只當場外安全網)"""
        rx, ry = self.size[0] / 2, self.size[1] / 2
        asset = (f'<hfield name="terrain" nrow="{self.ny}" ncol="{self.nx}" size="{rx:.4f} {ry:.4f} {Z_RANGE} 0.5"/>')
        xml = xml.replace("</asset>", f"    {asset}\n  </asset>", 1) if "</asset>" in xml else \
            xml.replace("<worldbody>", f"<asset>{asset}</asset>\n  <worldbody>", 1)
        g = [f'<geom name="terrain" type="hfield" hfield="terrain" pos="{rx:.4f} {ry:.4f} {-Z_BASE}" '
             f'rgba="0.55 0.56 0.58 1" friction="1.0 0.02 0.002"/>']
        for k, (x, y, hx, hy, mu) in enumerate(self.boxes):
            c = 0.35 + 0.5 * mu
            g.append(f'<geom name="fric{k}" type="box" pos="{x:.3f} {y:.3f} {-Z_BASE / 2:.3f}" '
                     f'size="{hx - 0.002:.3f} {hy - 0.002:.3f} {Z_BASE / 2:.3f}" rgba="{0.5 * c:.2f} {0.7 * c:.2f} {c:.2f} 1" '
                     f'friction="{mu} 0.02 0.002" priority="1"/>')
        if dock_geoms_fn is not None:
            for k, (x, y) in enumerate(self.docks):
                for e in dock_geoms_fn(0.0):
                    e = e.replace('name="dock_', f'name="d{k}_dock_')
                    g.append(f'<frame pos="{x:.3f} {y:.3f} 0">{e}</frame>')
        xml = xml.replace("</worldbody>", "\n".join("    " + e for e in g) + "\n  </worldbody>", 1)
        xml = xml.replace('<geom name="floor" type="plane" size="0 0 0.05"',
                          f'<geom name="floor" type="plane" pos="0 0 {-Z_BASE - 0.001}" size="0 0 0.05"', 1)
        return xml

    def upload(self, m):
        """把高度寫進 MuJoCo hfield_data (data 0..1 對應 z = −Z_BASE .. Z_RANGE − Z_BASE)"""
        hid = m.hfield("terrain").id
        adr = m.hfield_adr[hid]
        data = np.clip((self.H + Z_BASE) / Z_RANGE, 0.0, 1.0).astype(np.float32)
        m.hfield_data[adr:adr + data.size] = data.ravel()

    def save(self, path):
        np.savez_compressed(path, H=self.H, boxes=np.array(self.boxes), docks=np.array(self.docks),
                            rows=np.array(self.rows), tile=TILE, res=RES, z_base=Z_BASE)


if __name__ == "__main__":
    import time
    t = time.time()
    T = Terrain(0)
    print("grid", T.H.shape, "size m", T.size, "MB", T.H.nbytes / 1e6, "gen s", round(time.time() - t, 2))
    for r in T.rows:
        print(f"{ROW_NAME[r]:6s}", [f"{level_value(r, l)[0]}{level_value(r, l)[1]}" for l in range(N_LEVEL)],
              "z range", [round(float(T.H[T.rows.index(r) * T.n:(T.rows.index(r) + 1) * T.n].min()), 2),
                          round(float(T.H[T.rows.index(r) * T.n:(T.rows.index(r) + 1) * T.n].max()), 2)])
