"""示意剖面 (過膝軸、過兩支支柱的平面) + 扭力傳遞路徑 → img/05_剖面_扭力路徑.png
    python -B section.py
尺寸都來自 spring_asm.py; 原有 v1 零件 (大腿板 / 小腿板 / 6804 軸承) 用 params.py 的堆疊值。
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import spring_asm as S  # noqa: E402

font_manager.fontManager.addfont("C:/Windows/Fonts/msjh.ttc")
plt.rcParams["font.family"] = ["Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

C = dict(spring="#e8731c", thigh="#2f6fd6", shank="#23a06b", pu="#f2c200", pom="#ecebe4", old="#6b7079",
         steel="#b8bcc2", bronze="#b07a3a")


def box(ax, y0, y1, r0, r1, c, sym=True, **kw):
    for s in ((1, -1) if sym else (1,)):
        a, b = sorted((s * r0, s * r1))
        ax.add_patch(Rectangle((y0, a), y1 - y0, b - a, facecolor=c, edgecolor="#222", lw=0.8, **kw))


def main():
    st = S.stack()
    fig, ax = plt.subplots(figsize=(13, 11))
    # 原有 v1
    box(ax, 1.5, 13.5, 10, 26, C["old"])                       # 大腿板 (膝端)
    box(ax, 32, 44, 16, 26, C["old"])                          # 小腿板
    box(ax, 44, 48, 16, S.BOSS_D / 2, C["old"])                # 軸承凸台
    box(ax, 33, 40, 10, 16, C["steel"])                        # 6804 ×2
    box(ax, 40, 47, 10, 16, C["steel"])
    box(ax, -4, 48, -10, 10, C["steel"], sym=False)            # 原膝軸
    # 新零件
    box(ax, 48, st["shaft_ext"][1], -10, 10, C["thigh"], sym=False, alpha=0.9)
    box(ax, 48, st["shaft_ext"][1], -5, 5, "white", sym=False)                      # 中空
    box(ax, *S.SEAT_Y, S.SEAT_HOLE_D / 2, S.STANDOFF_R + 13, C["shank"])
    box(ax, *st["arbor"], 10.25, S.ARBOR_D / 2, C["pom"])
    for s in (1, -1):
        ax.add_patch(Rectangle((st["standoff"][0], s * S.STANDOFF_R - S.STANDOFF_D / 2), st["standoff"][1] - st["standoff"][0],
                               S.STANDOFF_D, facecolor=C["shank"], edgecolor="#222", lw=0.8))
        ax.add_patch(Rectangle((st["pu"][0], s * S.STANDOFF_R + (S.STANDOFF_D / 2 if s > 0 else -S.PU_OD / 2)),
                               st["pu"][1] - st["pu"][0], (S.PU_OD - S.STANDOFF_D) / 2, facecolor=C["pu"], edgecolor="#222", lw=0.8))
        ax.add_patch(Rectangle((st["pu"][0], s * S.STANDOFF_R + (-S.PU_OD / 2 if s > 0 else S.STANDOFF_D / 2)),
                               st["pu"][1] - st["pu"][0], (S.PU_OD - S.STANDOFF_D) / 2, facecolor=C["pu"], edgecolor="#222", lw=0.8))
    n, dm = S.coil_turns(91.6)
    y = S.COIL_Y0 + S.WIRE_D / 2
    for i in range(int(n) + 1):
        for s in (1, -1):
            ax.add_patch(Circle((y + i * S.PITCH + (S.PITCH / 2 if s < 0 else 0), s * dm / 2), S.WIRE_D / 2,
                                facecolor=C["spring"], edgecolor="#7a3a08", lw=0.6))
    box(ax, *st["collar"], 10, S.COLLAR_R, C["thigh"])
    ax.add_patch(Rectangle((st["collar"][0], S.COLLAR_R), S.COLLAR_T, S.LUG["r1"] - S.COLLAR_R, facecolor="none",
                           edgecolor=C["thigh"], lw=1.6, ls="--"))
    box(ax, *st["cap"], 13, S.STANDOFF_R + 10, C["shank"])
    box(ax, *st["cap"], 10, 13, C["bronze"])
    box(ax, *st["washer"], 4.5, S.END_WASHER[0] / 2, C["thigh"])
    box(ax, *st["screw"], -6.5, 6.5, C["steel"], sym=False)
    # 參考線
    ax.axhline(0, color="#999", lw=0.8, ls="-.")
    ax.axvline(S.Y_TIRE_OUT, color="#444", lw=1.2, ls="--")
    ax.text(S.Y_TIRE_OUT + 1.5, -40, f"輪胎外緣\ny_rel {S.Y_TIRE_OUT:.0f}", fontsize=11, va="top")
    ax.axvline(0, color="#444", lw=1.0, ls=":")
    ax.text(1, 74, "← 機身側板外表面 y_rel 0", fontsize=10)
    # 標字
    tags = [((7.5, 30), "大腿板"), ((38, 30), "小腿板"), ((40, -21), "6804×2"), ((47, 64), "① 座板"),
            ((105, 36.5), "③ 扭簧"), ((105, 19.5), "⑨ POM 心軸套"), ((105, 4), "② 膝軸加長 (中空)"),
            ((150, 30), "④ 錨定環"), ((150, 72), "⑥ PU 套"), ((100, 52), "⑤ 支柱"), ((178, 81), "⑦ 外蓋+銅套"),
            ((180, -20), "⑧"), ((163, 61), "")]
    for (x, yv), t in tags:
        if t:
            ax.text(x, yv, t, fontsize=12, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.annotate("④ 的凸耳 (在別的角度, 虛線示意)", xy=(163, 52), xytext=(118, 66), fontsize=10, color=C["thigh"],
                arrowprops=dict(arrowstyle="-", color=C["thigh"]))
    # 扭力路徑
    def arrow(p0, p1, c, txt=None, tx=None):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=22, lw=3, color=c, connectionstyle="arc3,rad=0.0"))
        if txt:
            ax.text(*tx, txt, color=c, fontsize=12, fontweight="bold")
    arrow((150, -26), (162, -26), C["thigh"])
    arrow((163, -14), (163, -6), C["thigh"])
    arrow((150, -7.5), (10, -7.5), C["thigh"], "藍線: 扭簧外腳 → ④ 錨定環 → ② 膝軸 D 形削平 → 大腿", (20, -88))
    arrow((58, -30), (49, -40), C["shank"], "綠線: 扭簧內腳 → ① 座板 → 小腿 (兩邊扭力大小相同、方向相反)", (20, -96))
    ax.text(110, -72, "外蓋 ⑦ 經 ⑤ 支柱把膝軸外端撐住 → 腳端約 1.2 kN 的力在籠內閉合，\n膝軸不會變成 120 mm 懸臂 (沒外蓋: σ 約 190 MPa；有外蓋: 約 13 MPa)",
            fontsize=11, ha="center", color="#333")
    ax.set_xlim(-8, 200)
    ax.set_ylim(-100, 88)
    ax.set_aspect("equal")
    ax.set_xlabel("y_rel (mm，距機身側板外表面，往外為正)")
    ax.set_ylabel("半徑 (mm)；上 = 支柱 ⑤B 方向、下 = ⑤A")
    ax.set_title("示意剖面（過膝軸與兩支柱）＋ 扭力傳遞路徑 — 站高 700 姿勢、左腿", fontsize=16)
    ax.grid(alpha=0.25)
    os.makedirs(os.path.join(HERE, "img"), exist_ok=True)
    p = os.path.join(HERE, "img", "05_剖面_扭力路徑.png")
    fig.tight_layout()
    fig.savefig(p, dpi=130)
    print("→", p)


if __name__ == "__main__":
    main()
