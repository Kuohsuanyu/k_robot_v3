"""把 render/*.png 加上標號、中文說明、顏色圖例 → img/。標號位置來自 render_blender.py 投影的 render/labels.json。
    python -B annotate.py
"""
import json
import math
import os
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import spring_asm as S  # noqa: E402

R = os.path.join(HERE, "render")
OUT = os.path.join(HERE, "img")
FONT = "C:/Windows/Fonts/msjh.ttc"
FONT_B = "C:/Windows/Fonts/msjhbd.ttc"
LAB = json.load(open(os.path.join(R, "labels.json"), encoding="utf-8"))

NAMES = {
    "1": "① 彈簧座板 6061 t6（4×M4 沉頭由小腿內側鎖入）",
    "2": "② 膝軸加長 Ø20/Ø10（D 形削平，扭力傳回大腿）",
    "3": f"③ 扭簧 線徑 7 / 中徑 52 / {S.N_FREE:.1f} 圈，零點 = 腿伸直",
    "4": "④ 錨定環 + 止擋凸耳 7075（D 形孔，跟大腿轉）",
    "5": "⑤ 支柱 Ø14 7075 ×2（跟小腿轉，兼限位柱）",
    "6": "⑥ PU 緩衝套 90A ×2（只在關節限位才碰）",
    "7": "⑦ 外蓋板 + 銅套（撐住膝軸外端，避免懸臂）",
    "8": "⑧ 端蓋墊圈 + M8 螺絲（軸向定位）",
    "9": "⑨ POM 心軸套 Ø34（扭簧內徑導引）",
}
COLORS = [("扭簧", "#e8731c"), ("跟大腿轉（藍）", "#2f6fd6"), ("跟小腿轉（綠）", "#23a06b"),
          ("PU 緩衝", "#f2c200"), ("POM", "#e6e6e0"), ("原有 v1 零件", "#4a4f57")]


def font(sz, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, sz)


def header(img, title, sub):
    W, H = img.size
    band = 110
    out = Image.new("RGB", (W, H + band), "white")
    out.paste(img, (0, band))
    d = ImageDraw.Draw(out)
    d.text((28, 14), title, fill="#111", font=font(40, True))
    d.text((30, 66), sub, fill="#555", font=font(24))
    return out, band


def legend_colors(d, x, y):
    for name, c in COLORS:
        d.rectangle((x, y + 4, x + 26, y + 26), fill=c, outline="#333")
        d.text((x + 36, y), name, fill="#222", font=font(22))
        y += 34
    return y


def callouts(img, band, pts, keys, box_x, box_y, step=44, side="right"):
    """標號圓圈放在右側欄 (對齊), 拉引線到零件上的點。"""
    d = ImageDraw.Draw(img)
    y = box_y
    shown = set()
    for k in keys:
        if k not in pts:
            continue
        px, py = pts[k][0], pts[k][1] + band
        num = k[0]
        label = NAMES[num] if num not in shown else None
        shown.add(num)
        tx = box_x
        d.line((px, py, tx - 18, y + 16), fill="#222", width=3)
        d.ellipse((px - 7, py - 7, px + 7, py + 7), fill="#222")
        d.ellipse((tx - 20, y - 2, tx + 16, y + 34), fill="white", outline="#222", width=3)
        d.text((tx - 2, y + 16), k if len(k) > 1 else num, fill="#111", font=font(20, True), anchor="mm")
        if label:
            d.text((tx + 26, y + 2), label, fill="#111", font=font(24))
        y += step
    return y


def overview():
    n = "01_overview_stand700"
    img = Image.open(os.path.join(R, n + ".png")).convert("RGB")
    img, band = header(img, "膝同軸扭簧（方案 B1）— 裝在哪裡", "站高 700 mm 姿勢（MuJoCo 模型網格），左腿膝蓋外側；右腿鏡像")
    d = ImageDraw.Draw(img)
    kx, ky = LAB[n]["pts"]["knee"]
    ky += band
    r = 95
    d.ellipse((kx - r, ky - r, kx + r, ky + r), outline="#e8731c", width=6)
    tx, ty = kx + 160, ky - 260
    d.line((kx + r * 0.7, ky - r * 0.7, tx, ty + 40), fill="#e8731c", width=4)
    d.rounded_rectangle((tx, ty - 10, tx + 560, ty + 120), 12, fill="white", outline="#e8731c", width=3)
    d.text((tx + 18, ty), "膝扭簧裝配（新增）", fill="#c4560b", font=font(30, True))
    d.text((tx + 18, ty + 44), "套在膝軸、裝在小腿外側，", fill="#222", font=font(24))
    d.text((tx + 18, ty + 78), "外緣仍在輪胎外緣以內（不加寬）", fill="#222", font=font(24))
    legend_colors(d, 30, img.size[1] - 34 * len(COLORS) - 20)
    img.save(os.path.join(OUT, "01_總覽_站高700.png"))


def closeup(n, out, title, sub, keys):
    img = Image.open(os.path.join(R, n + ".png")).convert("RGB")
    W, H = img.size
    pad = 760
    big = Image.new("RGB", (W + pad, H), "white")
    big.paste(img, (0, 0))
    big, band = header(big, title, sub)
    callouts(big, band, LAB[n]["pts"], keys, W + 50, band + 40, step=64)
    d = ImageDraw.Draw(big)
    legend_colors(d, W + 40, big.size[1] - 34 * len(COLORS) - 20)
    big.save(os.path.join(OUT, out))


def axial():
    names = [("extended", "伸直端"), ("stand700", "站高 700"), ("deep", "蹲最低")]
    tiles = []
    for p, cap in names:
        n = f"04_axial_{p}"
        im = Image.open(os.path.join(R, n + ".png")).convert("RGB")
        flex = LAB[n]["flex"]
        h = LAB[n]["h"] * 1000
        tq = S.K_SPRING * math.radians(flex)
        W, H = im.size
        t = Image.new("RGB", (W, H + 150), "white")
        t.paste(im, (0, 150))
        d = ImageDraw.Draw(t)
        d.text((20, 10), f"{cap}（髖高 {h:.0f} mm）", fill="#111", font=font(34, True))
        d.text((20, 60), f"膝彎 {flex:.1f}° → 扭簧 {tq:.1f} N·m", fill="#c4560b", font=font(28, True))
        _, a_ext, a_deep, _ = S.stop_geometry()
        if p == "extended":
            msg = f"凸耳靠近 ⑥A（{S.FLEX_STOP[0]}° 才碰）"
        elif p == "deep":
            msg = f"凸耳靠近 ⑥B（{S.FLEX_STOP[1]}° 才碰）"
        else:
            msg = "凸耳在中間，PU 不受力"
        d.text((20, 104), msg, fill="#333", font=font(24))
        pts = LAB[n]["pts"]
        for k in ("4", "6A", "6B"):
            if k in pts:
                px, py = pts[k][0], pts[k][1] + 150
                d.ellipse((px - 16, py - 16, px + 16, py + 16), fill="white", outline="#111", width=3)
                d.text((px, py), k, fill="#111", font=font(16, True), anchor="mm")
        tiles.append(t)
    W = sum(t.size[0] for t in tiles) + 20 * (len(tiles) - 1)
    H = tiles[0].size[1]
    out = Image.new("RGB", (W, H), "white")
    x = 0
    for t in tiles:
        out.paste(t, (x, 0))
        x += t.size[0] + 20
    out, band = header(out, "從外側沿膝軸看（拿掉 ⑦ 外蓋）— 止擋怎麼作用",
                       "④ 凸耳跟大腿轉、⑥ PU 套跟小腿轉；只有超出 MJCF 關節限位才互撞。扭簧也跟著繞緊（圈數 +0.1 → +0.43）")
    out.save(os.path.join(OUT, "04_止擋_三姿勢.png"))


def main():
    os.makedirs(OUT, exist_ok=True)
    overview()
    closeup("02a_closeup", "02a_特寫_組好.png", "膝部特寫 — 組好的樣子", "站高 700；外蓋 ⑦ 撐住膝軸外端，整組在輪胎外緣內",
            ["1", "3", "4", "5B", "6B", "7", "8"])
    closeup("02b_closeup_no_cap", "02b_特寫_拿掉外蓋.png", "膝部特寫 — 拿掉外蓋 ⑦⑧", "可以看到扭簧、錨定環凸耳、PU 限位套",
            ["1", "2", "3", "4", "5B", "6B", "6A"])
    closeup("03_explode", "03_爆炸圖.png", "爆炸圖 — 沿膝軸往外依序組裝", "組裝順序見 README 第 3 節（裝扭簧時先不接連桿，腿可伸直、彈簧不用預壓）",
            ["1", "9", "3", "4", "5A", "6A", "7", "8", "2"])
    axial()
    print("img/ 完成:", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
