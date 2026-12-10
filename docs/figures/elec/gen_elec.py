"""產生電路規劃 draw.io 圖 (power / comm / board)。改內容就改這支再跑, 也可以直接用 draw.io 開 .drawio 微調。

    python gen_elec.py      → power.drawio, comm.drawio, board.drawio
"""
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
FONT = "fontFamily=Microsoft JhengHei;"
BOX = "rounded=1;whiteSpace=wrap;html=1;arcSize=8;fillColor=#d5dbe0;strokeColor=#191919;" + FONT + "fontSize=13;"
WHITE = BOX.replace("#d5dbe0", "#ffffff")
DARK = BOX.replace("#d5dbe0", "#191919") + "fontColor=#ffffff;"
RED = BOX.replace("#d5dbe0", "#e8251a").replace("strokeColor=#191919", "strokeColor=#b81d14") + "fontColor=#ffffff;"
CANBOX = BOX.replace("#d5dbe0", "#e3eefb").replace("strokeColor=#191919", "strokeColor=#257de0")
TEXT = "text;html=1;align=left;verticalAlign=top;whiteSpace=wrap;" + FONT + "fontSize=12;fontColor=#191919;"
LANE = ("swimlane;startSize=32;html=1;rounded=1;arcSize=1;fillColor=#ffffff;strokeColor=#191919;strokeWidth=2;"
        + FONT + "fontSize=15;")
ZONE = ("rounded=1;arcSize=2;html=1;whiteSpace=wrap;fillColor=#f6f7f8;strokeColor=#9aa1a8;dashed=1;"
        "verticalAlign=top;align=left;spacingLeft=10;spacingTop=4;" + FONT + "fontSize=13;fontStyle=1;")
E = "edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;jettySize=auto;html=1;" + FONT + "fontSize=11;"
E_PWR = E + "strokeWidth=3;strokeColor=#191919;endArrow=block;endFill=1;"
E_LOG = E + "strokeWidth=2;strokeColor=#666666;endArrow=block;endFill=1;"
E_CAN = E + "strokeWidth=2;strokeColor=#257de0;endArrow=none;"
E_CANd = E_CAN + "dashed=1;"
E_SIG = E + "strokeWidth=1.5;strokeColor=#e8251a;dashed=1;endArrow=block;endFill=1;"


class D:
    def __init__(self, name, w, h):
        self.name, self.w, self.h, self.cells, self.n = name, w, h, [], 0

    def _id(self):
        self.n += 1
        return f"c{self.n}"

    def v(self, label, x, y, w, h, style=BOX, parent="1", cid=None):
        cid = cid or self._id()
        self.cells.append(f'<mxCell id="{cid}" value="{escape(label, {chr(34): "&quot;"})}" style="{style}" vertex="1" '
                          f'parent="{parent}"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        return cid

    def e(self, a, b, style=E_PWR, label="", pts=(), ex=None, en=None):
        cid = self._id()
        st = style
        if ex:
            st += f"exitX={ex[0]};exitY={ex[1]};exitDx=0;exitDy=0;"
        if en:
            st += f"entryX={en[0]};entryY={en[1]};entryDx=0;entryDy=0;"
        p = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts)
        geo = f'<mxGeometry relative="1" as="geometry"><Array as="points">{p}</Array></mxGeometry>' if pts else \
            '<mxGeometry relative="1" as="geometry"/>'
        self.cells.append(f'<mxCell id="{cid}" value="{escape(label, {chr(34): "&quot;"})}" style="{st}" edge="1" '
                          f'parent="1" source="{a}" target="{b}">{geo}</mxCell>')
        return cid

    def save(self):
        xml = (f'<?xml version="1.0" encoding="UTF-8"?>\n<mxfile host="drawio" version="26.0.0"><diagram name="{self.name}">'
               f'<mxGraphModel dx="{self.w}" dy="{self.h}" grid="1" gridSize="10" page="1" pageWidth="{self.w}" '
               f'pageHeight="{self.h}" background="#ffffff"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
               + "\n".join(self.cells) + "</root></mxGraphModel></diagram></mxfile>\n")
        (HERE / f"{self.name}.drawio").write_text(xml, encoding="utf-8")


def legend(d, x, y, items):
    d.v("<b>圖例</b>", x, y, 60, 24, TEXT)
    xx = x + 60
    for st, txt in items:
        a = d.v("", xx, y + 11, 1, 1, "text;html=1;")
        b = d.v("", xx + 46, y + 11, 1, 1, "text;html=1;")
        d.e(a, b, st)
        d.v(txt, xx + 52, y, 150, 24, TEXT)
        xx += 210


# ------------------------------------------------------------------ 電源圖
def power():
    d = D("power", 1640, 860)
    d.v("<b>電源配置</b>　XT60 主接頭 → 整合式電源分配板 (無人機 PDB 式) → 左腿 / 右腿各一路 15 A (每路 3 顆)；急停只切馬達電　<font color='#e8251a'>※ 規格待電源供應器實測後定版</font>",
        40, 18, 1500, 36, TEXT.replace("fontSize=12", "fontSize=18").replace("verticalAlign=top", "verticalAlign=middle"))

    bat = d.v("<b>電池 13S3P 21700</b><br>48.1 V 標稱 / 54.6 V 滿 / 39 V 截止<br><font color='#c0c5ca'>容量待選型 (≈ 10–13 Ah)</font>",
              40, 250, 230, 96, DARK)
    bms = d.v("<b>智慧 BMS (CAN 版)</b><br>13S、持續 ≥ 30 A、共口<br>CAN 回報 SOC/電流/單體/溫度/告警",
              40, 380, 230, 96, DARK.replace("#191919;strokeColor", "#2b2f33;strokeColor"))
    chg = d.v("<b>充電口 / 站架頂針</b><br>54.6 V 充電器 → BMS", 40, 520, 230, 60, WHITE)
    d.e(bat, bms, E_LOG, ex=(0.5, 1), en=(0.5, 0))
    d.e(chg, bms, E_LOG, ex=(0.5, 0), en=(0.5, 1))

    lane = d.v("<b>PDB-S　電源分配 + 訊號整合板</b>　(約 150 × 100 mm，鎖中層板)", 330, 80, 920, 700, LANE)
    pz = d.v("電源區 (48 V 大電流，2 oz 銅)", 10, 44, 900, 470, ZONE, parent=lane)
    sz = d.v("訊號區 (3.3 / 5 V，與電源區分割，可沿 V-cut 拆成獨立訊號板)", 10, 530, 900, 150, ZONE, parent=lane)

    # 電源區內元件 (座標相對 lane)
    xt = d.v("<b>XT60 輸入</b><br>12 AWG", 30, 250, 120, 60, BOX, parent=lane)
    fuse = d.v("<b>TVS + 主保險絲</b><br>30 A (58 V DC)", 180, 250, 150, 60, BOX, parent=lane)
    hs = d.v("<b>防火花 / 熱插拔開關</b><br>LM5069 類控制器 + 2× N-MOSFET<br><font color='#555'>上電限流 = 預充、斷路 35 A</font>",
             370, 230, 200, 100, BOX, parent=lane)
    es = d.v("<b>急停接頭</b><br>22 mm 蘑菇頭，常閉 ×2", 370, 90, 200, 60, RED, parent=lane)
    bus = d.v("<b>48 V 匯流排</b><br>母線電容<br>4×220 µF 63 V", 610, 80, 70, 400, DARK + "fontSize=12;", parent=lane)
    PW2 = E_PWR.replace("strokeWidth=3", "strokeWidth=2")
    for k, (side, yc) in enumerate((("左腿", 220), ("右腿", 420))):
        tag = "L" if k == 0 else "R"
        c = d.v(f"<b>CH-{tag}　{side}</b><br>15 A 保險絲 (58 V) → XT60", 720, yc - 80 - 30, 180, 60,
                BOX + "fontSize=12;", parent=lane)
        sp = d.v(f"<b>{side}分線電容板</b><br>1 → 3 + 470 µF<br><font color='#666'>腿根，參考 RP1 MCAP</font>", 1270, yc - 40, 160, 80, WHITE + "fontSize=12;")
        d.e(bus, c, E_PWR, ex=(1, (yc - 160) / 400), en=(0, 0.5))
        d.e(c, sp, E_PWR, label="14 AWG", ex=(1, 0.5), en=(0, 0.5))
        for j, nm in enumerate(("髖 RS04", "膝 RS04", "輪 RS03")):
            m = d.v(f"{side[0]}{nm}<br><font color='#666'>16 AWG</font>", 1460, yc - 82 + j * 60, 140, 44, WHITE + "fontSize=12;")
            d.e(sp, m, PW2, ex=(1, 0.5), en=(0, 0.5))
    lf = d.v("<b>邏輯保險絲 3 A</b><br><font color='#555'>取自開關前：急停不斷主控</font>", 180, 370, 170, 60, BOX, parent=lane)
    dc19 = d.v("<b>DC-DC 48 → 19 V 5 A</b>", 390, 370, 190, 40, BOX + "fontSize=12;", parent=lane)
    dc12 = d.v("<b>BEC 48 → 12 V / 5 V 3 A</b>", 390, 430, 190, 40, BOX + "fontSize=12;", parent=lane)

    d.e(bat, xt, E_PWR, label="XT60 · 12 AWG", ex=(1, 0.3), en=(0, 0.5), pts=[(300, 279), (300, 360)])
    d.e(xt, fuse, E_PWR)
    d.e(fuse, hs, E_PWR, ex=(1, 0.5), en=(0, 0.5))
    d.e(hs, bus, E_PWR, ex=(1, 0.5), en=(0, (360 - 80 - 80) / 400 + 0.0))
    d.e(es, hs, E_SIG, label="UVLO 拉低 → MOSFET 關斷", ex=(0.5, 1), en=(0.5, 0))
    d.e(fuse, lf, E_LOG, ex=(0.5, 1), en=(0.5, 0))
    d.e(lf, dc19, E_LOG, ex=(1, 0.3), en=(0, 0.5))
    d.e(lf, dc12, E_LOG, ex=(1, 0.8), en=(0, 0.5), pts=[(700, 498), (700, 530)])

    # 訊號區摘要
    sig = d.v("CAN-L / CAN-R 埠 (1 Mbps) · CAN-C 收發器 (BMS) · 急停輔助接點光耦 · 狀態 LED · 風扇 / IMU 5 V<br>"
              "<font color='#555'>細節見通訊圖與板面配置圖</font>", 30, 580, 560, 70, CANBOX, parent=lane)
    jet = d.v("<b>Jetson Orin Nano</b><br>19 V DC 輸入", 1320, 600, 150, 60, DARK)
    usb = d.v("USB hub / IMU / 風扇", 1320, 700, 150, 44, WHITE + "fontSize=12;")
    d.e(dc19, jet, E_LOG, ex=(1, 0.5), en=(0, 0.5), pts=[(925, 470), (925, 602), (1290, 602), (1290, 630)])
    d.e(dc12, usb, E_LOG, ex=(0.8, 1), en=(0, 0.5), pts=[(872, 622), (1270, 622), (1270, 722)])
    d.e(dc12, sig, E_LOG, label="5 V / 3.3 V", ex=(0.3, 1), en=(0.85, 0))
    d.e(bms, sig, E_CANd, label="CAN-C 500 kbps", ex=(1, 0.8), en=(0, 0.5), pts=[(300, 457), (300, 695)])

    d.v("<b>設計重點</b><br>• 每腿一路 15 A (58 V 刀型保險絲 + 熔斷 LED)，一條腿短路只斷那條腿<br>"
        "• 依據：10 顆馬達雙腿負重行走實測總電流 &lt; 30 A；本機 6 顆 → 2 × 15 A = 30 A，XT60 持續 30 A<br>"
        "• 定版前先用電源供應器實測各姿態電流 (見實測接線圖)<br>"
        "• 急停 = 硬體：常閉接點串在熱插拔 UVLO，不經軟體；第二組接點 → 光耦 → Jetson 記錄<br>"
        "• 急停後輪子回充電流經 MOSFET 本體二極體回電池 (BMS 需允許充電)，母線不會過壓<br>"
        "• BMS 走 CAN 回報 SOC/告警 → 控制端低電量先回站架，避免 BMS 斷電時直接倒地",
        40, 620, 250, 300, TEXT + "fontSize=11;")
    legend(d, 330, 800, [(E_PWR, "48 V 主電 (粗)"), (E_LOG, "邏輯電"), (E_CANd, "CAN"), (E_SIG, "急停訊號")])
    d.save()


# ------------------------------------------------------------------ 通訊圖
def comm():
    d = D("comm", 1640, 840)
    d.v("<b>通訊與控制拓樸</b>　三路 CAN：左腿 / 右腿 1 Mbps (USB-CAN-FD)，BMS 500 kbps (Jetson 內建 CAN + 板上收發器)",
        40, 18, 1560, 36, TEXT.replace("fontSize=12", "fontSize=18").replace("verticalAlign=top", "verticalAlign=middle"))
    imu = d.v("<b>IMU</b><br>USB / UART 200 Hz+", 40, 110, 200, 60, WHITE)
    rs = d.v("<b>RealSense (預留)</b><br>USB3 · 前板窗口", 40, 200, 200, 60, WHITE)
    wifi = d.v("<b>遙控 / 監看</b><br>WiFi · 手把 / 筆電", 40, 290, 200, 60, WHITE)
    jet = d.v("<b>Jetson Orin Nano</b><br>狀態估測 200 Hz · LQR / RL 50 Hz<br>停靠狀態機 · 看門狗 · 電量管理",
              380, 170, 300, 120, DARK)
    d.e(imu, jet, E_LOG, ex=(1, 0.5), en=(0, 0.2), pts=[(320, 140), (320, 194)])
    d.e(rs, jet, E_LOG, ex=(1, 0.5), en=(0, 0.5))
    d.e(wifi, jet, E_LOG, ex=(1, 0.5), en=(0, 0.8), pts=[(320, 320), (320, 266)])
    ucan = d.v("<b>USB-CAN-FD 雙通道</b><br>CAN0 / CAN1 · 1 Mbps", 760, 195, 220, 70, CANBOX)
    d.e(jet, ucan, E_LOG, label="USB", ex=(1, 0.54), en=(0, 0.5))

    firsts = []
    for k, (side, ids, y0) in enumerate((("左腿", (1, 2, 3), 80), ("右腿", (4, 5, 6), 300))):
        tag = "L" if k == 0 else "R"
        ln = d.v(f"<b>CAN-{tag} 菊鍊　{side}</b>", 1060, y0, 540, 150, LANE.replace("fontSize=15", "fontSize=13"))
        prev = None
        for j, (nm, i) in enumerate(zip(("髖 RS04", "膝 RS04", "輪 RS03"), ids)):
            m = d.v(f"{nm}<br>ID {i}", 20 + j * 130, 60, 110, 56, WHITE + "fontSize=12;", parent=ln)
            if prev:
                d.e(prev, m, E_CAN, ex=(1, 0.5), en=(0, 0.5))
            else:
                firsts.append(m)
            prev = m
        t = d.v("120 Ω<br>終端", 420, 66, 90, 44,
                "rounded=1;html=1;whiteSpace=wrap;fillColor=#ffffff;strokeColor=#257de0;dashed=1;" + FONT + "fontSize=11;", parent=ln)
        d.e(prev, t, E_CAN + "dashed=1;", ex=(1, 0.5), en=(0, 0.5))
    d.e(ucan, firsts[0], E_CAN, label="CAN0 → 板上 CAN-L 埠", ex=(1, 0.3), en=(0, 0.5), pts=[(1020, 216), (1020, 168)])
    d.e(ucan, firsts[1], E_CAN, label="CAN1 → 板上 CAN-R 埠", ex=(1, 0.7), en=(0, 0.5), pts=[(1020, 244), (1020, 388)])

    lane = d.v("<b>PDB-S 訊號區</b>", 380, 480, 640, 200, LANE)
    xc = d.v("<b>CAN-C 收發器</b><br>SN65HVD230 3.3 V<br>板端 120 Ω", 20, 50, 190, 80, CANBOX + "fontSize=12;", parent=lane)
    op = d.v("<b>急停輔助接點</b><br>光耦隔離 → GPIO", 230, 50, 160, 80, RED + "fontSize=12;", parent=lane)
    pt = d.v("<b>CAN-L / CAN-R 埠</b><br>GH 4P ×2 · 120 Ω 跳帽<br>狀態 LED ×8", 410, 50, 210, 80, CANBOX + "fontSize=12;", parent=lane)
    d.v("<font color='#555'>訊號區以 2×5 排針接電源區 (5 V、3.3 V、GND、急停狀態)；沿 V-cut 拆開即為獨立訊號板。</font>",
        20, 145, 600, 40, TEXT + "fontSize=12;", parent=lane)
    d.e(jet, xc, E_CAN, label="J17 CAN_TX / RX (mttcan)", ex=(0.38, 1), en=(0.5, 0))
    d.e(op, jet, E_SIG, label="GPIO", ex=(0.4, 0), en=(0.89, 1))
    bms = d.v("<b>智慧 BMS</b><br>CAN 2.0B 500 kbps<br>(依實際型號協定)", 40, 530, 210, 80, DARK)
    d.e(xc, bms, E_CAN, label="CAN-C", ex=(0, 0.5), en=(1, 0.5))
    legend(d, 1060, 480, [(E_LOG, "USB / 一般"), (E_CAN, "CAN"), (E_SIG, "急停訊號")])
    d.v("<b>說明</b><br>• 電源每腿一路 15 A (腿根 1 分 3)；CAN 每腿一條菊鍊：板 → 髖 → 膝 → 輪，兩端 120 Ω (板上跳帽 + 輪端)。"
        "1 Mbps 下分支要 &lt; 0.3 m，所以 CAN 不從板上星狀拉到每顆馬達<br>"
        "• BMS 速率 (250 / 500 kbps) 跟馬達不同 → 獨立 CAN-C，用 Jetson 內建 CAN (J17 需焊排針) + 板上收發器；不佔 USB-CAN 通道<br>"
        "• 馬達端接頭 (XT30 / XT30 2+2 / GH) 到貨確認後做轉接線　• 匯流排負載：50 Hz × 每路 6 frame ≈ 4%；500 Hz 也只約 39%",
        40, 720, 1560, 100, TEXT + "fontSize=12;")
    d.save()


# ------------------------------------------------------------------ 板面配置圖
def board():
    d = D("board", 1400, 900)
    d.v("<b>PDB-S 板面配置 (俯視，示意，實測後定版)</b>　150 × 100 mm，4×M3 鎖中層板預留孔；電源區 2 oz 銅、訊號區沿 V-cut 可拆",
        40, 18, 1300, 36, TEXT.replace("fontSize=12", "fontSize=18").replace("verticalAlign=top", "verticalAlign=middle"))
    S = 6  # 1 mm = 6 px
    X0, Y0 = 140, 110
    d.v("", X0, Y0, 150 * S, 100 * S, "rounded=1;arcSize=3;html=1;fillColor=#1f3b2d;strokeColor=#191919;strokeWidth=2;")
    # V-cut 分割線 (x = 110 mm)
    d.v("", X0 + 110 * S, Y0, 2, 100 * S, "html=1;fillColor=#e8251a;strokeColor=none;")
    d.v("<font color='#e8251a'><b>V-cut</b></font>", X0 + 110 * S - 30, Y0 - 26, 70, 24, TEXT)
    zl = TEXT.replace("fontColor=#191919", "fontColor=#cfe8d8") + "fontStyle=1;"
    d.v("電源區 48 V", X0 + 40 * S, Y0 + 100 * S - 30, 200, 24, zl)
    d.v("訊號區", X0 + 112 * S, Y0 + 6, 120, 24, zl)

    def part(label, x, y, w, h, style=BOX + "fontSize=11;"):
        return d.v(label, X0 + x * S, Y0 + y * S, w * S, h * S, style)

    part("<b>XT60</b><br>輸入", 0, 42, 16, 18, DARK + "fontSize=11;")
    part("TVS", 20, 44, 12, 8)
    part("主保險絲<br>30 A", 20, 55, 14, 11, BOX + "fontSize=10;")
    part("熱插拔<br>MOSFET ×2<br>+ LM5069", 38, 44, 22, 22)
    part("48 V 母線 + 電容 4×220 µF 63 V", 22, 30, 84, 8, DARK + "fontSize=11;")
    for i, tag in enumerate(("L", "R")):
        x = 30 + i * 46
        part(f"<b>XT60</b><br>CH-{tag}", x, 0, 18, 12, DARK + "fontSize=10;")
        part(f"F-{tag} 15 A<br>+ LED", x, 15, 18, 11, BOX + "fontSize=10;")
    part("邏輯保險絲 3 A", 64, 44, 40, 8, BOX + "fontSize=10;")
    part("DC-DC<br>19 V 5 A", 64, 56, 20, 16, WHITE + "fontSize=10;")
    part("BEC<br>12 / 5 V", 86, 56, 18, 16, WHITE + "fontSize=10;")
    part("急停<br>JST-XH", 20, 80, 14, 14, RED + "fontSize=10;")
    part("19 V 出<br>→ Jetson", 0, 76, 16, 14, BOX + "fontSize=10;")
    d.v("左 / 右腿 2 路 XT60 輸出在上緣板邊 (板尺寸實測定版後可縮小)", X0 + 22 * S, Y0 + 100 * S + 6, 420, 24, TEXT)
    # 訊號區
    part("CAN-L<br>GH 4P", 113, 8, 14, 12, CANBOX + "fontSize=10;")
    part("CAN-R<br>GH 4P", 131, 8, 14, 12, CANBOX + "fontSize=10;")
    part("120 Ω 跳帽 ×3", 113, 23, 32, 7, CANBOX + "fontSize=10;")
    part("SN65HVD230<br>CAN-C", 113, 34, 16, 14, CANBOX + "fontSize=10;")
    part("BMS<br>GH 4P", 131, 34, 14, 14, CANBOX + "fontSize=10;")
    part("J17 → Jetson<br>(CAN TX/RX/3V3)", 113, 52, 32, 10, CANBOX + "fontSize=10;")
    part("光耦<br>急停狀態", 113, 66, 16, 12, RED + "fontSize=10;")
    part("GPIO<br>排針", 131, 66, 14, 12, BOX + "fontSize=10;")
    part("LED ×8 · 5 V 風扇 / IMU", 113, 82, 32, 12, BOX + "fontSize=10;")
    part("2×5 排針 (5V/3V3/GND/急停)", 102, 72, 6, 22, BOX + "fontSize=9;horizontal=0;")
    for (mx, my) in ((4, 4), (146, 4), (4, 96), (146, 96)):
        d.v("", X0 + mx * S - 9, Y0 + my * S - 9, 18, 18, "ellipse;html=1;fillColor=#d5dbe0;strokeColor=#191919;")
    d.v("M3 安裝孔 ×4", X0 + 150 * S + 12, Y0 + 96 * S - 12, 120, 24, TEXT)
    d.v("<b>線材</b><br>電池 → XT60：12 AWG<br>每腿主幹：14 AWG (15 A)<br>分線 → 馬達：16 AWG<br>CAN：24 AWG 雙絞<br><br><b>製作</b><br>"
        "4 層 2 oz、電源區大面積銅 + 開窗上錫<br>電源 / 訊號 GND 單點接在 XT60 負極附近<br>"
        "高電流走線避開訊號區；V-cut 兩側不走線",
        X0 + 150 * S + 30, Y0, 280, 380, TEXT)
    d.save()


# ------------------------------------------------------------------ 實測接線圖
def bench():
    d = D("bench", 1640, 760)
    d.v("<b>定版前實測</b>　電源供應器取代電池，機器人做到各姿態，量每腿電流 → 決定保險絲 / 線徑 / 分電板規格",
        40, 18, 1560, 36, TEXT.replace("fontSize=12", "fontSize=18").replace("verticalAlign=top", "verticalAlign=middle"))
    psu = d.v("<b>直流電源供應器</b><br>48 V，限流先設 10 A → 逐步放寬<br>OVP 設 54 V", 40, 170, 230, 90, DARK)
    dio = d.v("<b>防逆流二極體</b><br>蕭特基 100 V ≥ 30 A<br><font color='#555'>回充電流不進電供</font>", 320, 170, 200, 90, BOX)
    cap = d.v("<b>母線電容 + 洩放</b><br>≥ 1000 µF 63 V<br>煞車電阻模組 (&gt; 52 V 導通)", 570, 170, 220, 90, BOX)
    es = d.v("<b>急停 (常閉)</b><br>串在電供輸出 / 繼電器", 320, 70, 200, 56, RED)
    d.e(psu, dio, E_PWR, label="12 AWG", ex=(1, 0.5), en=(0, 0.5))
    d.e(dio, cap, E_PWR, ex=(1, 0.5), en=(0, 0.5))
    d.e(es, dio, E_SIG, ex=(0.5, 1), en=(0.5, 0))
    for k, (side, yc) in enumerate((("左腿", 160), ("右腿", 350))):
        f = d.v(f"<b>{side} 臨時保險絲</b><br>15 A 58 V", 850, yc - 30, 170, 60, BOX)
        clamp = d.v("鉤表 (DC)<br>量這條主幹", 1060, yc - 30, 130, 60, CANBOX + "fontSize=12;")
        d.e(cap, f, E_PWR, ex=(1, 0.3 if k == 0 else 0.7), en=(0, 0.5))
        d.e(f, clamp, E_PWR, ex=(1, 0.5), en=(0, 0.5))
        for j, nm in enumerate(("髖 RS04", "膝 RS04", "輪 RS03")):
            m = d.v(f"{side[0]}{nm}", 1260, yc - 75 + j * 54, 130, 42, WHITE + "fontSize=12;")
            d.e(clamp, m, E_PWR.replace("strokeWidth=3", "strokeWidth=2"), ex=(1, 0.5), en=(0, 0.5))
    pc = d.v("<b>筆電 / Jetson</b><br>USB-CAN 讀各馬達 iq、電壓<br>記錄 CSV (100 Hz)", 850, 470, 260, 80, DARK)
    d.v("<b>量測欄位</b><br>電供顯示總電流 (峰值保持)<br>每腿鉤表 (持續 / 峰值)<br>各馬達 iq → 扭矩<br>母線電壓 (看回充上升)",
        1160, 460, 250, 120, TEXT)
    d.v("<b>測試姿態 (依序)</b><br>① 吊架：腿 PD 保持、各關節掃角<br>② 站姿 d = 334 靜止 1 min<br>"
        "③ 蹲姿 d = 170 靜止 1 min<br>④ 站架坐下 → 起身 (峰值)<br>⑤ 原地平衡 + 前後 0.5 / 1 m/s、急煞<br>⑥ 推擾、小坡 (選做)",
        40, 300, 330, 220, TEXT + "fontSize=13;")
    d.v("<b>注意</b><br>• 一般電源供應器不能吸收回充：下蹲、坐下、輪子減速時馬達會往母線灌電 → 電壓上升、OVP 跳脫或損壞電供。"
        "所以要二極體隔開 + 母線電容 + 煞車電阻 (或在二極體後並一顆小電池吸收)<br>"
        "• 會讓馬達動的程式由使用者執行、隨時可 Ctrl-C；扭力上限先 30%<br>"
        "• 定版規則：每腿保險絲 ≈ 實測 1 s 級峰值 × 1.5 取標準值；線徑看持續電流",
        40, 600, 1560, 120, TEXT + "fontSize=12;")
    legend(d, 420, 560, [(E_PWR, "48 V 主電"), (E_SIG, "急停")])
    d.save()


if __name__ == "__main__":
    power()
    comm()
    board()
    bench()
    print("ok")
