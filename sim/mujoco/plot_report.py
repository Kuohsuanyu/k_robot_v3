"""把 log/dock_run.csv 與 log/terrain_run.csv 畫成報告用圖 → docs/figures/sim/*.png
小倍數 (small multiples) 共用時間/距離軸, 每格一種量 (不用雙 y 軸); 階段用淺灰帶標示。
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dock_scene import TERRAIN, RAMP_DEG, terrain_geoms
import math

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "docs", "figures", "sim"))
os.makedirs(OUT, exist_ok=True)

INK, INK2, GRID = "#191919", "#666666", "#e3e6ea"
S1, S2 = "#257de0", "#f47230"          # 類別色 slot 1, 2
ACCENT = "#e8251a"
plt.rcParams.update({
    "font.family": ["Microsoft JhengHei", "Segoe UI", "sans-serif"], "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "lines.linewidth": 1.6, "savefig.dpi": 220, "legend.frameon": False,
})

PH = ["APPROACH", "CROUCH", "GLIDE", "SIT", "DOCKED", "EXTEND", "RISE", "BALANCE", "LEAVE"]
PH_ZH = ["駛近", "蹲低", "滑入", "坐下", "停靠", "伸腿", "起身", "平衡", "離開"]


def phase_bands(ax, t, ph, label=False):
    edges = [0] + [i for i in range(1, len(ph)) if ph[i] != ph[i - 1]] + [len(ph) - 1]
    for k in range(len(edges) - 1):
        a, b = t[edges[k]], t[edges[k + 1]]
        p = int(ph[edges[k]])
        if p % 2 == 1:
            ax.axvspan(a, b, color="#f1f3f5", zorder=0, lw=0)
        if label:
            ax.text((a + b) / 2, 1.02, PH_ZH[p], transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=8, color=INK)


def dock():
    R = np.loadtxt(os.path.join(HERE, "log", "dock_run.csv"), delimiter=",", skiprows=1)
    t, z, pitch, Fs, Fw, Fst = R[:, 0], R[:, 3], R[:, 4], R[:, 5], R[:, 6], R[:, 7]
    hip, knee, ph = np.abs(R[:, 9]), np.abs(R[:, 10]), R[:, 12]
    fig, ax = plt.subplots(4, 1, figsize=(7.2, 7.4), sharex=True, gridspec_kw=dict(hspace=0.38))
    for a in ax:
        phase_bands(a, t, ph, label=(a is ax[0]))
    ax[0].plot(t, z * 1000, color=INK)
    ax[0].axhline(425, color=ACCENT, lw=0.8, ls="--")
    ax[0].text(t[-1], 428, "機身底貼座板 425", color=ACCENT, ha="right", va="bottom", fontsize=7.5)
    ax[0].set_ylabel("髖高 mm")
    ax[0].set_title("髖高 (腿長) — 588 站姿 → 431 懸空滑入 → 404 停靠 (輪離地 21 mm) → 588", pad=16)
    ax[1].plot(t, pitch, color=INK)
    ax[1].set_ylabel("機身俯仰 °")
    ax[1].set_title("機身俯仰 — 停靠/起身時 < 0.5°")
    ax[2].plot(t, Fw, color=S1, label="輪子-地面")
    ax[2].plot(t, Fs, color=S2, label="機身-座板")
    ax[2].set_ylabel("法向力 N")
    ax[2].legend(loc="center left", ncol=2, fontsize=8, bbox_to_anchor=(0.0, 0.33))
    ax[2].set_title("重量轉移 — 坐下時整機 311 N 移到座板, 起身時移回輪子")
    ax[3].plot(t, hip, color=S1, label="髖 RS04")
    ax[3].plot(t, knee, color=S2, label="膝 RS04", ls=(0, (4, 2)))
    ax[3].axhline(40, color=ACCENT, lw=0.8, ls="--")
    ax[3].text(3.0, 41.5, "RS04 額定 40 N·m (峰值 120)", color=ACCENT, fontsize=7.5)
    ax[3].set_ylabel("|力矩| N·m (左腿)")
    ax[3].set_xlabel("時間 s")
    ax[3].legend(loc="lower left", ncol=2, fontsize=8)
    ax[3].set_title("腿部力矩 — 起身峰值 43 N·m, 只持續 ~1 s")
    for a in ax:
        a.margins(x=0)
    fig.savefig(os.path.join(OUT, "dock_timeline.png"), bbox_inches="tight")
    plt.close(fig)


def terrain():
    R = np.loadtxt(os.path.join(HERE, "log", "terrain_run.csv"), delimiter=",", skiprows=1)
    x, z, pitch, v, tL, tR = R[:, 1], R[:, 2], R[:, 3], R[:, 5], R[:, 7], R[:, 8]
    terrain_geoms()                 # 填入 TERRAIN 的各段位置
    # 地面輪廓
    a = math.radians(RAMP_DEG)
    x0, L, Lt = TERRAIN["x_ramp"], TERRAIN["L_ramp"], TERRAIN["L_top"]
    run, H = L * math.cos(a), L * math.sin(a)
    gx = np.linspace(x.min(), x.max(), 2000)
    gz = np.zeros_like(gx)
    gz += np.clip((gx - x0) / run, 0, 1) * H
    gz -= np.clip((gx - (x0 + run + Lt)) / run, 0, 1) * H
    xb, xs = TERRAIN["x_bump"], TERRAIN["x_step"]
    gz += np.where(np.abs(gx - xb) < 0.03, np.sqrt(np.clip(0.03 ** 2 - (gx - xb) ** 2, 0, None)), 0)
    gz += np.where((gx > xs) & (gx < xs + 0.6), 0.02, 0)
    fig, ax = plt.subplots(4, 1, figsize=(7.2, 7.0), sharex=True, gridspec_kw=dict(hspace=0.4,
                                                                                 height_ratios=[1.3, 1, 1, 1]))
    ax[0].fill_between(gx, -0.05, gz * 1000, color="#d5dbe0", lw=0)
    ax[0].plot(gx, gz * 1000, color=INK2, lw=1)
    ax[0].plot(x, z * 1000, color=INK, label="髖軸高度")
    for xx, lab in ((x0 + run / 2, "上坡 8°"), (x0 + run + Lt / 2, "平台"), (x0 + 1.5 * run + Lt, "下坡 8°"),
                    (xb, "減速丘 3 cm"), (xs + 0.3, "台階 2 cm")):
        ax[0].text(xx, -40, lab, ha="center", va="top", fontsize=7.5, color=INK)
    ax[0].set_ylim(-120, 820)
    ax[0].set_ylabel("高度 mm")
    ax[0].set_title("地形剖面與髖軸軌跡 (0.8 m/s 巡航, 同一個 LQR 基準控制器)")
    ax[1].plot(x, v, color=INK)
    ax[1].axhline(0.8, color=INK2, lw=0.8, ls=":")
    ax[1].set_ylabel("速度 m/s")
    ax[1].set_title("速度 — 上坡掉到 ~0.6, 下坡 ~1.0, 越過減速丘時瞬間降到 ~0.4")
    ax[2].plot(x, pitch, color=INK)
    ax[2].set_ylabel("機身俯仰 °")
    ax[2].set_title("機身俯仰 — 坡道上自動前/後傾 ~6° 讓重心保持在輪軸上方")
    ax[3].plot(x, 0.5 * (tL + tR), color=INK)
    ax[3].set_ylabel("單輪力矩 N·m")
    ax[3].set_xlabel("沿行進方向位置 x  m")
    ax[3].set_title(f"單輪力矩 (左右相同) — 峰值 {np.abs(0.5 * (tL + tR)).max():.1f} N·m, RS03 額定 20 / 峰值 60")
    for a_ in ax:
        a_.margins(x=0)
    fig.savefig(os.path.join(OUT, "terrain_profile.png"), bbox_inches="tight")
    plt.close(fig)


def gains():
    """髖高增益排程: K_phi / K_phidot、重心距輪軸 l、輪前後偏移 x_w 對髖高 (小倍數, 一格一量)"""
    import mujoco
    from dock_scene import load_scene
    from wip_ctrl import GainSchedule
    m = load_scene(dock=False, terrain=False, visual=False)
    gs = GainSchedule(m, hs=np.linspace(0.395, 0.600, 24))
    h = gs.h * 1000
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.3), constrained_layout=True)
    ax[0].plot(h, gs.K[:, 1], color=S1, marker="o", ms=2.5)
    ax[0].set_title("俯仰角增益 K_φ  (N·m/rad)")
    ax[1].plot(h, np.array(gs.l) * 1000, color=S1, marker="o", ms=2.5)
    ax[1].set_title("重心距輪軸 l  (mm)")
    ax[2].plot(h, gs.xw * 1000, color=S1, marker="o", ms=2.5)
    ax[2].set_title("輪軸前後偏移 x_w  (mm, 負 = 往後)")
    for a in ax:
        a.set_xlabel("髖高 h  (mm)")
        a.axvline(588, color=ACCENT, lw=0.8, ls="--")
        a.axvline(431, color=INK2, lw=0.8, ls=":")
    ax[0].text(586, ax[0].get_ylim()[1], "站姿 588 ", color=ACCENT, fontsize=7.5, va="top", ha="right")
    ax[2].text(433, ax[2].get_ylim()[1], " 滑入 431", color=INK2, fontsize=7.5, va="top", ha="left")
    p = os.path.join(OUT, "gain_schedule.png")
    fig.savefig(p)
    print("→", p)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    dock()
    terrain()
    gains()
    print("→", OUT)
