# 電控影片後製：python elecpost.py <畫面資料夾> <輸出.mp4> [--sheet 圖.png] [--gif 圖.gif]　環境 （Isaac Sim 環境）
# 標示、字幕、配樂沿用 k1post.py；數字讀 electronics/check.json、ebox.json，不手寫
import sys, os, json, subprocess
import numpy as np, cv2, imageio_ffmpeg
from PIL import Image, ImageDraw
from concurrent.futures import ThreadPoolExecutor
A = sys.argv[1:]; arg = lambda k: A[A.index(k) + 1] if k in A else None; D, OUT = A[0], A[1]; H0 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H0); EL = os.path.join(H0, "..", "electronics")
import k1films as KF, k1music as KM
sys.argv = [sys.argv[0], next(iter(KF.FILMS)), D, OUT]; import k1post as P
W, H, FPS = P.W, P.H, P.FPS; ease, out3, text, font, dim, CYN, WHT, GRY, GRN, ORG, RED = P.ease, P.out3, P.text, P.font, P.dim, P.CYN, P.WHT, P.GRY, P.GRN, P.ORG, P.RED
CK = json.load(open(os.path.join(EL, "check.json"), encoding="utf-8")); EB = json.load(open(os.path.join(EL, "ebox.json"), encoding="utf-8"))["size_LWH"]
assert not CK["self"] and not CK["parts"] and not any(CK["lift"].values()) and not any(CK["drive"].values()) and not CK["led_blocked"], "干涉檢查沒有全過，先修設計"
# pins：鍵、名稱、說明、左右、高度、出現時間
S_ = [
    dict(id="e_hero", sec=3.6, title=("電控配置", "訊號板 v1 裝進箱體")),
    dict(id="e_open", sec=3.6, cap=("打開上蓋", "訊號板、Jetson、電控箱在同一層，IMU 在上層平台")),
    dict(id="e_plan", sec=7.4, pins=[("imu", "IMU", "在箱體正中間", "l", 640, 1.7), ("box", "電控箱預留位置", "最大 %.0f×%.0f×%.0f mm" % tuple(EB), "l", 250, 2.3), ("jet", "Orin Nano Super", "接頭朝前", "l", 860, 2.9), ("brd", "訊號板 v1", "160×100 mm，平躺", "r", 300, 3.5)]),
    dict(id="e_board", sec=6.6, pins=[("p12", "12 V 輸入", "11～13.2 V，不可接 48 V", "l", 170, .4), ("led", "狀態燈", "%d 顆，從上面都看得到" % CK["led"], "r", 170, .9), ("gl", "接線空間 %.0f mm" % int(CK["gaps"]["端子到箱壁"]), "12 V 輸出這一側", "r", 560, 1.6), ("gr", "接線空間 %.0f mm" % int(CK["gaps"]["板子到Jetson"]), "5 V 輸出這一側", "l", 860, 2.2), ("can", "4 路 CAN", "左腿、右腿、BMS、備用", "r", 900, 2.8)]),
    dict(id="e_deck", sec=5.6, cap=("四柱兩層平台", "共 %d 個 M3 孔，之後要加的東西直接鎖" % sum(CK["holes"]))),
    dict(id="e_swap", sec=6.6, cap=("每一塊都能單獨拿起", "螺絲只有兩種：M3×10、M4×10 內六角"), pins=[("top", "第二層", "4 顆 M4", "l", 170, 1.5), ("imu", "IMU 平台", "4 顆 M4", "l", 380, 2.3), ("jet", "Jetson 托盤", "4 顆 M4", "l", 620, 3.0), ("brd", "訊號板", "4 顆 M3", "r", 420, 3.8)]),
    dict(id="e_mark", sec=5.4, cap=("裝反，放不進去", "定位銷和柱子不對稱，箭頭朝前")),
    dict(id="power", sec=7.0, card="power"), dict(id="end", sec=5.0, card="end")]
_C = {}
def cams(i): return _C.setdefault(i, json.load(open(os.path.join(D, i, "cam.json"))))
def pins(d, g, s, c, t, a):
    Q = cams(s["id"])["pin"]
    for k, n, ds, sd, yb, t0 in s["pins"]:
        u = t - t0
        if u <= 0: continue
        x, y = P.proj(c, Q[k]); left = sd == "l"; xo = 96 if left else W - 96; P.lock(g, (x, y), u, 26); ln = max(font(42).getlength(n), font(27, 500).getlength(ds)) + 24; xe = xo + (ln if left else -ln); sg = -1 if left else 1; go = out3((u - .15) / .45); p0 = (x + sg * 26, y); m = (p0[0] + (xe - p0[0]) * min(1, go * 2), p0[1] + (yb - p0[1]) * min(1, go * 2)); L = [p0, m] + ([(xe + (xo - xe) * (go * 2 - 1), yb)] if go > .5 else []); g.line(L, fill=dim(CYN, a), width=3, joint="curve")
        for s_, sz, w, dy, dl, col in ((n, 42, 700, -56, .3, WHT), (ds, 27, 500, 12, .45, WHT)): z = int(max(0, (u - dl) / .03)); q = font(sz, w).getlength(s_); text(d, (xo if left else xo - q, yb + dy), s_[:z], sz, a, col, w)
PW = np.asarray(Image.open(os.path.join(EL, "圖", "示意圖_3_供電分配.png")).convert("RGB")).astype(np.float32)
FLOW = [(RED, [(300, 415), (410, 415)]), (RED, [(640, 415), (700, 415)]), (RED, [(920, 415), (980, 415)]), (RED, [(1180, 415), (1300, 415), (1300, 283), (1420, 283)]), (RED, [(1180, 415), (1420, 415)]), (RED, [(1180, 415), (1300, 415), (1300, 543), (1420, 543)]), (ORG, [(670, 415), (670, 715), (700, 715)]), (ORG, [(1180, 715), (1420, 715)]), (GRN, [(1640, 770), (1640, 850)])]
def along(L, f):
    s = [np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(L, L[1:])]; r = f * sum(s)
    for a, b, q in zip(L, L[1:], s):
        if r <= q: return a[0] + (b[0] - a[0]) * r / q, a[1] + (b[1] - a[1]) * r / q
        r -= q
    return L[-1]
def power(d, g, t, end):
    x = np.arange(W, dtype=np.float32); f = out3(t / 1.8) * (W + 300); m = np.clip((f - x) / 260, 0, 1); im = PW * m[None, :, None] * ease(end / .35)
    if t > 1.5:
        for c, L in FLOW:
            n = max(1, round(sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(L, L[1:])) / 110))
            for k in range(n): p = along(L, ((t * 1.1 / n) + k / n) % 1.); g.ellipse([p[0] - 8, p[1] - 8, p[0] + 8, p[1] + 8], fill=dim(tuple(int(v * .4 + 153) for v in c), ease((t - 1.5) / .4) * ease(end / .35)))
    return im
def endc(d, g, t, end):
    a = min(1, end / .5); text(d, (W / 2, 190), "CAD 檢查結果", 44, a * ease(t / .4), GRY, 500, "mm")
    for i, (v, nm, sb) in enumerate((("0", "處干涉", "新零件和箱體、電池、面板件"), ("2", "種內六角螺絲", "M3×10 共 %d 顆、M4×10 共 %d 顆" % (CK["screws"]["M3x10"], CK["screws"]["M4x10"])), ("%d" % sum(CK["holes"]), "個預留孔", "兩層平台，間距 10 mm"))): x = W / 2 + (i - 1) * 580; b = a * ease((t - .3 - .3 * i) / .4); text(d, (x, 450), v, 210, b, WHT, 700, "mm"); text(d, (x, 616), nm, 34, b, CYN, 600, "mm"); text(d, (x, 670), sb, 27, b, GRY, 400, "mm")
    text(d, (W / 2, 900), "下一步：打樣、配線、實機測試", 34, a * ease((t - 1.6) / .5), GRY, 400, "mm"); return P.bgcard(0)
def shot(s, i):
    n = round(s["sec"] * FPS); t = i / FPS; end = s["sec"] - t; ov = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(ov); gi = Image.new("RGB", (W, H)); g = ImageDraw.Draw(gi)
    if s.get("card"): im = dict(power=power, end=endc)[s["card"]](d, g, t, end)
    else:
        im = cv2.imdecode(np.fromfile(os.path.join(D, s["id"], "%04d.jpg" % i), np.uint8), 1)[..., ::-1].astype(np.float32); c = cams(s["id"])["cam"][i]; a = min(ease((t - .1) / .35), ease(end / .25))
        if s.get("title"): q = 1 - out3((t - .2) / .8); b = min(ease((t - .2) / .5), ease(end / .35)); im *= 1 - .7 * b * np.clip(1 - np.arange(W, dtype=np.float32) / (W * .55), 0, 1)[None, :, None]; text(d, (110 - 50 * q, H / 2 - 40), s["title"][0], 150, b, WHT, 800, "lm"); text(d, (118 - 50 * q, H / 2 + 84), s["title"][1], 46, b * ease((t - .5) / .4), GRY, 400, "lm")
        if s.get("cap"): P.scrim(im, ease(t / .3)); P.cap(d, s["cap"], t, end)
        if s.get("pins"): P.corners(g, out3(t / .6) * a); pins(d, g, s, c, t, a)
        if not s.get("title"): text(d, (W - 64, 62), "模擬畫面", 22, .85 * a, WHT, 400, "ra")
    B = np.asarray(ov).astype(np.float32); al = B[..., 3:] / 255
    if al.any() and not s.get("card"): sm = cv2.resize(al[..., 0], (W // 4, H // 4), interpolation=cv2.INTER_AREA); im = im * (1 - cv2.resize(np.clip(cv2.GaussianBlur(sm, (0, 0), 7) * 3.5, 0, .8), (W, H))[..., None])
    im = P.glow(im, np.asarray(gi)); im = im * (1 - al) + B[..., :3] * al
    if i < 4 and s is not S_[0]: im = im + (255 - im) * (.34 * (1 - i / 4)) * np.array([.75, .92, 1.], np.float32)
    if s is S_[0]: im = im * ease(t / .5)
    if s is S_[-1]: im = im * ease(end / .8)
    return np.clip(im, 0, 255).astype(np.uint8)
if __name__ == "__main__":
    cnt = lambda s: int(round(s["sec"] * FPS))
    if arg("--sheet"):
        L = [(s, cnt(s) * k // 10) for s in S_ for k in (4, 8)]
        with ThreadPoolExecutor(6) as ex: R = [cv2.resize(x, (800, 450), interpolation=cv2.INTER_AREA) for x in ex.map(lambda q: shot(*q), L)]
        R += [np.zeros_like(R[0])] * (-len(R) % 4)
        I = np.vstack([np.hstack(R[k:k + 4]) for k in range(0, len(R), 4)]); cv2.imencode(".jpg", I[..., ::-1])[1].tofile(arg("--sheet")); sys.exit()
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    if arg("--gif"):      # README 預覽動圖：配置＋拆裝
        T = [(s, i) for s in S_ if s["id"] in ("e_plan", "e_swap") for i in range(0, cnt(s), 3)]; p = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "800x450", "-r", "10", "-i", "-", "-vf", "split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", arg("--gif")], stdin=subprocess.PIPE)
        with ThreadPoolExecutor(8) as ex: [p.stdin.write(cv2.resize(x, (800, 450), interpolation=cv2.INTER_AREA).tobytes()) for x in ex.map(lambda q: shot(*q), T)]
        p.stdin.close(); print("動圖", p.wait(), "%.1f MB" % (os.path.getsize(arg("--gif")) / 1e6)); sys.exit()
    T = [(s, i) for s in S_ for i in range(cnt(s))]; tot = len(T) / FPS; cut = np.cumsum([s["sec"] for s in S_])[:-1].tolist(); wav = OUT[:-4] + ".wav"; KM.save(wav, KM.make(tot, cut, seed=7))
    p = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H), "-r", str(FPS), "-i", "-", "-i", wav, "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
    with ThreadPoolExecutor(8) as ex:
        for a in range(0, len(T), 48): [p.stdin.write(im.tobytes()) for im in ex.map(lambda q: shot(*q), T[a:a + 48])]
    p.stdin.close(); print("結束碼", p.wait(), "%d 格 %.1f 秒 %.0f MB" % (len(T), tot, os.path.getsize(OUT) / 1e6), OUT); os.remove(wav)
