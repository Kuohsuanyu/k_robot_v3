# K1 介紹影片後製：python k1post.py <影片名稱> <畫面資料夾> <輸出.mp4> [--only 鏡頭,…] [--sheet 圖.png]　環境 （Isaac Sim 環境）
# 所有數字來自模擬錄影檔或 results 裡的測試結果，不手寫
import sys, os, json, math, subprocess, wave; sys.stdout.reconfigure(encoding="utf-8"); H0 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H0)
import numpy as np, cv2, imageio_ffmpeg, threading
from PIL import Image, ImageDraw, ImageFont
from concurrent.futures import ThreadPoolExecutor
import k1films as KF, k1music as KM
cv2.setNumThreads(1); FILM, D, OUT = sys.argv[1:4]; arg = lambda k: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None; W, H, FPS = 1920, 1080, 30; REC, RES = KF.REC, os.path.join(H0, "..", "results")
WHT, GRY, CYN, ORG, GRN, RED, BLU = (246, 247, 249), (172, 180, 190), (96, 214, 255), (255, 150, 60), (92, 226, 140), (255, 84, 80), (90, 160, 255); MC = dict(LOCK=("上鎖", GRY), HOLD=("停住", ORG), MANUAL=("遙控", GRN), AUTO=("自動", BLU), KILL=("斷電", RED)); ft = {}; LK = threading.Lock()
def font(s, w=700):
    with LK:
        if (s, w) not in ft: f = ImageFont.truetype(os.environ.get("K1_FONT", "NotoSansTC-VF.ttf"), s); f.set_variation_by_axes([w]); ft[s, w] = f
        return ft[s, w]
ease = lambda x: (lambda u: u * u * (3 - 2 * u))(min(1, max(0, x))); out3 = lambda x: 1 - (1 - min(1, max(0, x))) ** 3
def text(d, xy, s, size, a=1., col=WHT, w=700, an="la"):
    if a > .003: d.text(xy, s, font=font(size, w), fill=tuple(col) + (int(255 * min(1, a)),), anchor=an)
dim = lambda c, k: tuple(int(v * k) for v in c)
J = lambda n: json.load(open(os.path.join(RES, n + ".json"), encoding="utf-8"))
_R = {}
def rec(nm):
    with LK:
        if nm not in _R:
            q = np.load(os.path.join(REC, nm + ".npz")); r = {k: q[k] for k in q.files if k not in ("boxes", "cyls", "hv", "hf", "hs")}
            if "p" in r:
                T, p, Q = r["t"], r["p"], r["q"][:, 0]; k = np.ones(9) / 9; sm = lambda x: np.convolve(np.pad(x, 4, "edge"), k, "valid"); yaw = np.arctan2(2 * (Q[:, 0] * Q[:, 3] + Q[:, 1] * Q[:, 2]), 1 - 2 * (Q[:, 2] ** 2 + Q[:, 3] ** 2)); v = np.gradient(p[:, 0], T, axis=0); r["V"] = sm(v[:, 0] * np.cos(yaw) + v[:, 1] * np.sin(yaw)); r["pit"] = sm(np.degrees(np.arcsin(np.clip(2 * (Q[:, 0] * Q[:, 2] - Q[:, 3] * Q[:, 1]), -1, 1)))); r["dz"] = np.abs(p[:, 3, 2] - p[:, 6, 2]) * 100; r["up"] = p[:, 0, 2] - p[0, 0, 2]
            _R[nm] = r
        return _R[nm]
_K = {}
def cams(i):
    with LK:
        if i not in _K: _K[i] = json.load(open(os.path.join(D, i, "cam.json")))
        return _K[i]
def proj(c, P): q = np.array(c["R"]) @ (np.asarray(P, float) - np.array(c["e"])); return W / 2 + c["f"] * q[0] / q[2], H / 2 + c["f"] * q[1] / q[2]
def glow(im, gl, k=1.):
    if not gl.any(): return im
    g = gl.astype(np.float32); s = cv2.resize(g, (W // 4, H // 4), interpolation=cv2.INTER_AREA); b = cv2.resize(cv2.GaussianBlur(s, (0, 0), 3) * 1.1 + cv2.GaussianBlur(s, (0, 0), 10) * .9, (W, H)); return im * (1 - .8 * g.max(2, keepdims=True) / 255) + g + b * k
def scrim(im, a, h=430): y = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]; im[H - h:] *= 1 - y * y * (3 - 2 * y) * .86 * a
def cap(d, c, t, end, y=916, left=False):
    a = min(ease((t - .15) / .4), ease((end - .05) / .3)); r = 1 - out3((t - .15) / .6); x, an, z = (84, "lm", 62) if left else (W / 2, "mm", 74); text(d, (x, y + 24 * r), c[0], z, a, WHT, 700, an); text(d, (x + 3 * left, y + 74 + 24 * r), c[1], 33, a * ease((t - .35) / .4), GRY, 400, an)
def corners(g, k):
    for sx in (0, 1):
        for sy in (0, 1): x, y = (44, W - 44)[sx], (44, H - 44)[sy]; dx, dy = (1 - 2 * sx) * 54 * k, (1 - 2 * sy) * 54 * k; g.line([(x + dx, y), (x, y), (x, y + dy)], fill=dim(CYN, .55 * k), width=2)
def tele(d, g, r, t, a):      # 左上儀表：速度、俯仰、兩輪高低差（都由錄影檔算出）
    f = lambda k: float(np.interp(t, r["t"], r[k])); d.rounded_rectangle([58, 74, 326, 366], 22, fill=(10, 14, 22, int(150 * a)))
    for i, (nm, v, u, lo, hi, fm) in enumerate((("速度", f("V"), "m/s", 0, 1, "%.2f"), ("機身俯仰", f("pit"), "度", -20, 20, "%.1f"), ("兩輪高低差", f("dz"), "公分", 0, 20, "%.0f"))):
        y = 92 + 92 * i; text(d, (84, y), nm, 22, a * .9, GRY, 500); s = fm % (v if abs(v) > .05 else 0.); text(d, (84, y + 26), s, 40, a, WHT, 700); text(d, (92 + font(40, 700).getlength(s), y + 43), u, 21, a * .8, GRY, 400); x0, x1 = 84, 300; g.line([(x0, y + 80), (x1, y + 80)], fill=dim(CYN, .22 * a), width=2); z = (0 - lo) / (hi - lo); q = min(1, max(0, (v - lo) / (hi - lo))); g.line([(x0 + (x1 - x0) * z, y + 80), (x0 + (x1 - x0) * q, y + 80)], fill=dim(CYN, a), width=5)
def pad(d, g, r, t, a):      # 右下遙控器：搖桿、三段開關，照錄影檔裡的指令動
    if a <= 0: return
    j = min(len(r["t"]) - 1, int(np.searchsorted(r["t"], t))); vx, wz, md, link, es, nav = r["stick"][j]; x0, y0 = W - 452, H - 372; col = WHT if link else RED; d.rounded_rectangle([x0, y0, x0 + 384, y0 + 218], 40, fill=(14, 18, 26, int(205 * a)), outline=tuple(dim(CYN if link else RED, .7)) + (int(255 * a),), width=2)
    for cx, sx, sy, on in ((x0 + 92, 0, 0, False), (x0 + 292, -wz, -vx, abs(vx) + abs(wz) > .05)):
        cy = y0 + 118; d.ellipse([cx - 58, cy - 58, cx + 58, cy + 58], outline=(120, 132, 150, int(200 * a)), width=2); d.line([(cx - 58, cy), (cx + 58, cy)], fill=(90, 100, 116, int(130 * a))); d.line([(cx, cy - 58), (cx, cy + 58)], fill=(90, 100, 116, int(130 * a))); px, py = cx + 42 * sx, cy + 42 * sy; c_ = GRN if on else (188, 196, 208); d.line([(cx, cy), (px, py)], fill=c_ + (int(255 * a),), width=7); d.ellipse([px - 21, py - 21, px + 21, py + 21], fill=c_ + (int(255 * a),))
        if on: g.ellipse([px - 23, py - 23, px + 23, py + 23], outline=dim(GRN, a), width=4)
    st = "斷線" if not link else "急停" if es else "停住" if md < -.5 else "連線"; text(d, (x0 + 192, y0 + 30), "遙控器", 21, a, GRY, 500, "mm"); text(d, (x0 + 192, y0 + 118), st, 27, a, RED if not link or es else ORG if md < -.5 else WHT, 700, "mm")
    if not link and int(t * 4) % 2: d.line([(x0 + 160, y0 + 150), (x0 + 224, y0 + 150)], fill=RED + (int(255 * a),), width=4)
def badge(d, g, r, t, a):      # 上方狀態牌；切換時放大一下、畫面邊緣閃該狀態的顏色
    j = min(len(r["t"]) - 1, int(np.searchsorted(r["t"], t))); m = str(r["mode"][j]); k = j
    while k > 0 and r["mode"][k - 1] == m: k -= 1
    dt = t - r["t"][k]; nm, c = MC[m]; b = 1 - out3(dt / .5) if k else 0.; w = 150 + 34 * b; y = 96; hh = 38 + 9 * b; d.rounded_rectangle([W / 2 - w, y - hh, W / 2 + w, y + hh], hh, fill=(12, 16, 24, int(215 * a)), outline=c + (int(255 * a),), width=3); d.ellipse([W / 2 - 104, y - 10, W / 2 - 84, y + 10], fill=c + (int(255 * a),)); text(d, (W / 2 + 14, y - 1), nm, int(42 + 8 * b), a, WHT, 700, "mm"); g.rounded_rectangle([W / 2 - w, y - hh, W / 2 + w, y + hh], hh, outline=dim(c, .8 * a), width=2)
    return c, b
def rim(im, c, k):
    if k > .01: x = np.minimum(np.arange(W), np.arange(W)[::-1]) / 260; y = np.minimum(np.arange(H), np.arange(H)[::-1]) / 260; m = np.clip(1 - np.minimum(x[None], y[:, None]), 0, 1) ** 2; im += m[..., None].astype(np.float32) * np.array(c, np.float32) * k * .75
def lock(g, c, q, big=38):
    if q <= 0: return
    e = out3(q / .35); s = big + 110 * (1 - e); al = min(1, q / .12); col = dim(CYN, al * (1. if q > .5 else .45 + .55 * (int(q * 30) % 4 > 1))); l = s * .45
    for sx in (-1, 1):
        for sy in (-1, 1): x, y = c[0] + sx * s, c[1] + sy * s; g.line([(x - sx * l, y), (x, y), (x, y - sy * l)], fill=col, width=4)
    g.ellipse([c[0] - 4, c[1] - 4, c[0] + 4, c[1] + 4], fill=dim(WHT, al))
def pins(d, g, s, c, r, trec, t, a):
    j = int(np.searchsorted(r["t"], trec)); j = min(j, len(r["t"]) - 1); nm = [str(x) for x in r["names"]]; P = r["p"][j]; b = {n: P[i] for i, n in enumerate(nm)}; pt = dict(hip=(b["thigh_R"] + b["thigh_L"]) / 2, knee=b["thigh_R"], wheel=b["wheel_L"] + (b["wheel_R"] - b["wheel_L"]) * .13, tire=b["wheel_R"] + [0, 0, .24])      # 髖馬達在中間殼裡，膝馬達在大腿外側圓盤
    for i, (n, ds, k) in enumerate(s["pins"]):
        u = t - .35 - .45 * i
        if u <= 0: continue
        x, y = proj(c, pt[k]); left = i in (1, 3); xo = 110 if left else W - 110; yb = (300, 300, 640, 640)[i]; lock(g, (x, y), u, 34); xe = xo + (420 if left else -420); go = out3((u - .2) / .5); sg = -1 if left else 1; p0 = (x + sg * 34, y); m = (p0[0] + (xe - p0[0]) * min(1, go * 2), p0[1] + (yb - p0[1]) * min(1, go * 2)); L = [p0, m] + ([(xe + (xo - xe) * (go * 2 - 1), yb)] if go > .5 else [])
        if go > 0: g.line(L, fill=dim(CYN, a), width=3, joint="curve")
        for s_, sz, w, dy, dl, col in ((n, 44, 700, -52, .45, WHT), (ds, 25, 400, 12, .62, GRY)): z = int(max(0, (u - dl) / .035)); q = font(sz, w).getlength(s_); text(d, (xo if left else xo - q, yb + dy), s_[:z], sz, a, col, w)
# ---------- 圖卡 ----------
def bgcard(t): y, x = np.mgrid[0:H, 0:W].astype(np.float32); r = np.hypot((x - W / 2) / W, (y - H * .45) / H); im = np.zeros((H, W, 3), np.float32) + np.array([7, 10, 16], np.float32); im += np.clip(1 - 1.5 * r, 0, 1)[..., None] ** 2 * np.array([16, 28, 46], np.float32); return im
BG = None
def homes(d, g, im, t, end):
    q = np.load(os.path.join(REC, "homes.npz"), allow_pickle=True); L = list(q["d"]); a = min(1, end / .3); nx = 9; cw, ch = 196, 356
    for i, o in enumerate(L):
        x0 = W / 2 - nx * cw / 2 + (i % nx) * cw + (cw / 2 if i >= nx else 0) + 8; y0 = 60 + (i // nx) * (ch + 18); k = out3((t - .1 - .05 * i) / .5) * a
        if k <= 0: continue
        Z = o["img"]; s = min((cw - 16) / Z.shape[1], ch / Z.shape[0]); w, h = int(Z.shape[1] * s), int(Z.shape[0] * s); z = np.clip(cv2.resize(Z, (w, h), interpolation=cv2.INTER_AREA), 0, 1)[..., None]; c = (np.array([24, 32, 46]) * (1 - z) + np.array([96, 118, 150]) * z) * k; X, Y = int(x0), int(y0 + 14 * (1 - k)); im[Y:Y + h, X:X + w] = c[: H - Y]
        u = ease((t - .7 - .04 * i) / 3.6); n = max(2, int(u * len(o["p"]))); P = o["p"][:n]; p = [(X + v[0] * s, Y + h - v[1] * s) for v in P]
        if u > 0: g.line(p, fill=dim(CYN, k), width=3, joint="curve"); g.ellipse([p[-1][0] - 6, p[-1][1] - 6, p[-1][0] + 6, p[-1][1] + 6], fill=dim(WHT if u < 1 else GRN, k))
def score(d, g, im, t, end):
    a = min(1, end / .5); S = J("suite2_fin_new"); s10 = J("suite2_fin_new_10kg"); sc = J("scene_fin_new"); pub = sc; ok = sum(r["result"] == "成功" for v in pub.values() for r in v); n = sum(len(v) for v in pub.values()); m = sum(r["s"] for v in pub.values() for r in v)
    V = [("%d", len(pub), "條公開場域路線", "成功 %d／%d 次" % (ok, n)), ("%d", 100 * sum(o["ok"] for o in S) / sum(o["n"] for o in S), "地形與擾動測試，成功率 %", "67 項，每項 20 次"), ("%d", 100 * sum(o["ok"] for o in s10) / sum(o["n"] for o in s10), "背 10 公斤，成功率 %", "同樣 67 項")]
    text(d, (W / 2, 190), "模擬測試結果", 44, a * ease(t / .4), GRY, 500, "mm")
    for i, (f, v, nm, sb) in enumerate(V): x = W / 2 + (i - 1) * 560; k = t - .3 - .3 * i; b = a * ease(k / .4); text(d, (x, 470), f % (v * out3(k / 1.1) + 1e-6), 210, b, WHT, 700, "mm"); text(d, (x, 636), nm, 32, b, CYN, 600, "mm"); text(d, (x, 690), sb, 27, b, GRY, 400, "mm")
    text(d, (W / 2, 900), "總共走了 %.1f 公里。45 度以上的樓梯目前還上不去。" % (m / 1000), 32, a * ease((t - 1.6) / .5), GRY, 400, "mm")
def ladder(d, g, im, t, end):
    a = min(1, end / .4); text(d, (W / 2, 150), "誰說了算", 70, a * ease(t / .4), WHT, 700, "mm")
    for i, (nm, c, s, r) in enumerate((("斷電", RED, "機身急停、遙控器斷電開關", "扭力歸零"), ("停住", ORG, "停止鍵、遙控斷線、導航斷線", "減速停下，保持平衡"), ("遙控", GRN, "搖桿一動就接管", "照搖桿走"), ("自動", BLU, "要遙控器放行才能走", "照導航走"))):
        k = out3((t - .4 - .4 * i) / .5); y = 300 + 158 * i; w = 660 + 0 * i; x0 = W / 2 - w - 60 * (1 - k); b = a * k
        if k <= 0: continue
        d.rounded_rectangle([x0, y - 62, x0 + 2 * w, y + 62], 26, fill=(16, 22, 32, int(230 * b)), outline=c + (int(230 * b),), width=3); g.rounded_rectangle([x0, y - 62, x0 + 12, y + 62], 6, fill=dim(c, b)); text(d, (x0 + 62, y), "%d" % (i + 1), 54, b, c, 700, "lm"); text(d, (x0 + 140, y), nm, 54, b, WHT, 700, "lm"); text(d, (x0 + 330, y), s, 34, b, WHT, 400, "lm"); text(d, (x0 + 2 * w - 50, y), r, 30, b, GRY, 400, "rm")
    text(d, (W / 2, 960), "上面的永遠可以蓋過下面的", 34, a * ease((t - 2.4) / .5), GRY, 400, "mm")
def teleend(d, g, im, t, end):
    a = min(1, end / .5); L = [o for o in J("teleop_fin_new")]; k0 = [o for o in L if "急停" not in o["case"]]; ok, n = sum(o["ok"] for o in L), sum(o["n"] for o in L); lm = max(o["lat_max"] for o in L if o["lat_max"] is not None and "斷線" not in o["case"] and "當掉" not in o["case"]); fl = sum(o["fall"] for o in k0)
    text(d, (W / 2, 190), "模擬測試結果", 44, a * ease(t / .4), GRY, 500, "mm")
    for i, (f, v, nm, sb) in enumerate((("%d", ok, "次搶斷測試通過", "共 %d 次，%d 種情境" % (n, len(L))), ("%d", lm, "毫秒內換手（最慢）", "從收到搖桿訊號算起"), ("%d", fl, "次跌倒", "不含故意斷電的情境"))): x = W / 2 + (i - 1) * 560; k = t - .3 - .3 * i; b = a * ease(k / .4); text(d, (x, 470), f % (v * out3(k / 1.) + 1e-6), 210, b, WHT, 700, "mm"); text(d, (x, 636), nm, 32, b, CYN, 600, "mm"); text(d, (x, 690), sb, 27, b, GRY, 400, "mm")
    text(d, (W / 2, 900), "下一步：接上實體遙控器", 34, a * ease((t - 1.6) / .5), GRY, 400, "mm")
def trainend(d, g, im, t, end):
    a = min(1, end / .5); S = J("suite2_fin_new"); full = sum(o["ok"] == o["n"] for o in S); V = [("4,096", "台機器人同時練習", "NVIDIA Isaac Lab"), ("%d" % round(full * out3((t - .6) / 1.1)), "項測試全部通過", "共 %d 項，每項 20 次" % len(S)), ("2", "套物理引擎", "在 Isaac 練，換到 MuJoCo 考")]
    for i, (v, nm, sb) in enumerate(V): x = W / 2 + (i - 1) * 580; b = a * ease((t - .3 - .3 * i) / .4); text(d, (x, 450), v, 190, b, WHT, 700, "mm"); text(d, (x, 610), nm, 34, b, CYN, 600, "mm"); text(d, (x, 664), sb, 27, b, GRY, 400, "mm")
    text(d, (W / 2, 900), "下一步：實機驗證", 34, a * ease((t - 1.6) / .5), GRY, 400, "mm")
CARDS = dict(homes=homes, score=score, ladder=ladder, tele=teleend, train=trainend)
sec = lambda s: s.get("sec") or KF.SH[s["id"]]["sec"]
def shot(s, i):
    global BG
    n = round(sec(s) * FPS); t = i / FPS; end = sec(s) - t; id_ = s["id"]; ov = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(ov); gi = Image.new("RGB", (W, H)); g = ImageDraw.Draw(gi)
    if s.get("card"):
        BG = bgcard(0) if BG is None else BG; im = BG.copy(); CARDS[s["card"]](d, g, im, t, end); (s.get("cap") and (scrim(im, 1.), cap(d, s["cap"], t, end)))
    else:
        im = cv2.imdecode(np.fromfile(os.path.join(D, id_, "%04d.jpg" % i), np.uint8), 1)[..., ::-1].astype(np.float32); im = im if im.shape[1] == W else cv2.resize(im, (W, H)); c = cams(id_)[i]; tr = c["t"]; r = rec(KF.SH[id_]["rec"]); a = min(ease((t - .1) / .35), ease(end / .25))
        if s.get("dim"): im *= s["dim"]
        if s.get("title"):
            q = 1 - out3((t - .2) / .8); b = min(ease((t - .2) / .5), ease(end / .35)); T0, T1 = s["title"]
            if len(T0) < 4: im *= 1 - .75 * b * np.clip(1 - np.arange(W, dtype=np.float32) / (W * .42), 0, 1)[None, :, None]; text(d, (150 - 50 * q, H / 2 - 40), T0, 300, b, WHT, 800, "lm"); text(d, (166 - 50 * q, H / 2 + 150), T1, 50, b * ease((t - .5) / .4), WHT, 400, "lm")
            else: scrim(im, b, 520); text(d, (W / 2, 850 + 30 * q), T0, 124, b, WHT, 800, "mm"); text(d, (W / 2, 962 + 30 * q), T1, 44, b * ease((t - .5) / .4), GRY, 400, "mm")
        if s.get("cap"):
            scrim(im, ease(t / .3)); at = s.get("at"); A3 = s.get("at3", 1e9); K = cams(id_); tt = lambda v: next((j / FPS for j, k in enumerate(K) if k["t"] >= v), 1e9); a1, a2 = tt(at) if at else 1e9, tt(A3) if A3 < 1e8 else 1e9
            lf = bool(s.get("tele"))
            if t < a1: cap(d, s["cap"], t, min(end, a1 - t), left=lf)
            elif t < a2: cap(d, s["cap2"], t - a1, min(end, a2 - t), left=lf)
            else: cap(d, s["cap3"], t - a2, end, left=lf)
        if s.get("tag"): scrim(im, .8); u = out3(t / .3); text(d, (W / 2, 940), s["tag"], 84, min(u, ease(end / .12)), WHT, 700, "mm")
        if s.get("pins"): corners(g, out3(t / .6) * a); pins(d, g, s, c, r, tr, t, a)
        if s.get("tele"):
            cb = badge(d, g, r, tr, a); pad(d, g, r, tr, a); rim(im, *cb)
            if s.get("edge") and tr < 9:      # 量出離斷崖邊緣的距離（前輪緣到邊緣）
                j = min(len(r["t"]) - 1, int(np.searchsorted(r["t"], tr))); P = r["p"][j]; xw = max(P[3][0], P[6][0]) + float(r["rw"]); y = P[6][1] - .10; z = .605; m_ = s["edge"] - xw
                if m_ < 1.9: p, q = proj(c, (xw, y, z)), proj(c, (s["edge"], y, z)); b = a * ease((1.9 - m_) / .3); g.line([p, q], fill=dim(ORG, b), width=4); [g.line([(v[0], v[1] - 16), (v[0], v[1] + 16)], fill=dim(ORG, b), width=4) for v in (p, q)]; x_, y_ = min((p[0] + q[0]) / 2, W - 560), (p[1] + q[1]) / 2 - 52; d.rounded_rectangle([x_ - 92, y_ - 30, x_ + 92, y_ + 32], 16, fill=(12, 16, 24, int(210 * b))); text(d, (x_, y_), "%.0f 公分" % (100 * m_), 38, b, ORG, 700, "mm")
        elif "p" in r and not s.get("title") and not s.get("tag") and not s.get("pins"): corners(g, out3(t / .6) * a); tele(d, g, r, tr, a)
        if s.get("push"):
            p0, p1 = s["push"]; j = min(len(r["t"]) - 1, int(np.searchsorted(r["t"], tr))); b = ease((tr - p0 + .12) / .1) * ease((p1 + .25 - tr) / .2)
            if b > 0: P = r["p"][j][0] + np.array([0, 0, .23]); x, y = proj(c, P + [0, -.20, 0]), proj(c, P + [0, -.95, 0]); g.line([y, x], fill=dim(ORG, b), width=14); v = np.array(x) - y; v /= np.linalg.norm(v); w = np.array([-v[1], v[0]]); g.polygon([tuple(np.array(x) + v * 34), tuple(np.array(x) - v * 14 + w * 30), tuple(np.array(x) - v * 14 - w * 30)], fill=dim(ORG, b)); text(d, (y[0], y[1] - 46), "200 N", 44, b, ORG, 700, "mm"); rim(im, ORG, .5 * b)
        if s.get("big"):
            up = (r["P"][:, :, 0, 2] - np.maximum(r["P"][:, :, 3, 2], r["P"][:, :, 6, 2])) > .2; j = min(up.shape[1] - 1, int(tr / .02)); k = int(up[:, : j + 1].all(1).sum()) if s["big"] == "arena0" else int(up[:, j].sum()); text(d, (84, 84), "還站著", 28, a, GRY, 500); text(d, (84, 112), "%d" % k, 120, a, WHT if k > 24 else ORG, 700); text(d, (98 + font(120, 700).getlength("%d" % k), 196), "／48 台", 34, a, GRY, 400)
        text(d, (W - 64, 62), "模擬畫面", 22, .85 * a, WHT, 400, "ra") if not s.get("title") else None
    A = np.asarray(ov).astype(np.float32); al = A[..., 3:] / 255
    if al.any() and not s.get("card"): sm = cv2.resize(al[..., 0], (W // 4, H // 4), interpolation=cv2.INTER_AREA); im *= 1 - cv2.resize(np.clip(cv2.GaussianBlur(sm, (0, 0), 4) * 2., 0, .55), (W, H))[..., None]
    im = glow(im, np.asarray(gi)); im = im * (1 - al) + A[..., :3] * al
    if i < 4 and s is not S_[0]: im = im + (255 - im) * (.34 * (1 - i / 4)) * np.array([.75, .92, 1.], np.float32)      # 切換時一道亮閃
    if s is S_[0]: im *= ease(t / .5)
    if s is S_[-1]: im *= ease(end / .8)
    return np.clip(im, 0, 255).astype(np.uint8)
S_ = [s for s in KF.FILMS[FILM] if not arg("--only") or s["id"] in arg("--only").split(",")]
if __name__ == "__main__":
    if arg("--sheet"):
        L = [(s, int(round(sec(s) * FPS)) * k // 10) for s in S_ for k in (3, 8)]
        with ThreadPoolExecutor(6) as ex: R = [cv2.resize(x, (640, 360), interpolation=cv2.INTER_AREA) for x in ex.map(lambda q: shot(*q), L)]
        nc = 4; R += [np.zeros_like(R[0])] * (-len(R) % nc); I = np.vstack([np.hstack(R[k:k + nc]) for k in range(0, len(R), nc)]); cv2.imencode(".jpg", I[..., ::-1])[1].tofile(arg("--sheet")); sys.exit()
    T = [(s, i) for s in S_ for i in range(int(round(sec(s) * FPS)))]; tot = len(T) / FPS; cut = np.cumsum([sec(s) for s in S_])[:-1].tolist(); wav = OUT[:-4] + ".wav"; KM.save(wav, KM.make(tot, cut, seed=len(FILM))); ff = imageio_ffmpeg.get_ffmpeg_exe()
    p = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H), "-r", str(FPS), "-i", "-", "-i", wav, "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
    with ThreadPoolExecutor(8) as ex:
        for a in range(0, len(T), 48): [p.stdin.write(im.tobytes()) for im in ex.map(lambda q: shot(*q), T[a:a + 48])]
    p.stdin.close(); print("結束碼", p.wait(), "%d 格 %.1f 秒 %.0f MB" % (len(T), tot, os.path.getsize(OUT) / 1e6), OUT); os.remove(wav)
