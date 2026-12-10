"""LQR 基準 vs RL 策略: 逐段量化比較 + 疊圖 + 左右並排影片

用法: python compare.py --run rl_v1_walk      (需先跑 evaluate.py --video 與 evaluate.py --expert --video)
      python compare.py --left runs/rl_v1_walk/eval --left-name "RL v1" --right runs/exp_hard/eval --right-name "exp_hard" --out runs/exp_hard/compare_v2
輸出: compare.png、compare.json、compare.mp4 (上: 左右機器人, 下: 即時曲線 + 時間游標)、compare_small.gif
"""
import argparse
import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from evaluate import SCRIPT  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load(path):
    with open(path, encoding="utf-8") as f:
        cols = f.readline().strip().split(",")
    R = np.loadtxt(path, delimiter=",", skiprows=1)
    return {c: R[:, i] for i, c in enumerate(cols)}


def seg_metrics(D):
    t = D["t"]
    out = []
    for (t0, vx, wz, name), nxt in zip(SCRIPT[:-1], SCRIPT[1:]):
        m = (t >= t0) & (t < nxt[0])
        ts, ev, ew = t[m] - t0, D["vx"][m] - vx, D["wz"][m] - wz
        tail = ts > ts[-1] - 1.0                       # 段落最後 1 s 當穩態
        # 穩定時間: 主要指令軸誤差此後一直維持在 ±10 % 階躍 (至少 0.05) 內的起始時間
        prev = [s for s in SCRIPT if s[0] < t0]
        pv, pw = (prev[-1][1], prev[-1][2]) if prev else (0.0, 0.0)
        if abs(vx - pv) >= abs(wz - pw):
            e, step = ev, abs(vx - pv)
        else:
            e, step = ew, abs(wz - pw)
        band = max(0.1 * step, 0.05)
        outside = np.where(np.abs(e) >= band)[0]
        settle = (float(ts[outside[-1]]) + 0.02 if len(outside) else 0.0)
        if len(outside) and outside[-1] == len(e) - 1:
            settle = float("inf")                       # 到段落結束都沒進入誤差帶
        out.append(dict(seg=name, settle_s=settle if step > 0 else None,
                        vx_ss=float(np.abs(ev[tail]).mean()), wz_ss=float(np.abs(ew[tail]).mean()),
                        vx_rmse=float(np.sqrt((ev ** 2).mean())), wz_rmse=float(np.sqrt((ew ** 2).mean()))))
    return out


def totals(D):
    dt = np.diff(D["t"]).mean()
    p = np.stack([D[f"pbus_{i}"] for i in range(6)], 1).sum(1)
    il = np.stack([D["ileg_L"], D["ileg_R"]], 1)
    return dict(
        vx_rmse=float(np.sqrt(((D["vx"] - D["cmd_vx"]) ** 2).mean())),
        wz_rmse=float(np.sqrt(((D["wz"] - D["cmd_wz"]) ** 2).mean())),
        energy_Wh=float(np.maximum(p, 0).sum() * dt / 3600),
        p_mean_W=float(p.mean()),
        i_leg_mean=float(il.mean()),
        i_leg_peak=float(np.stack([D["ileg_L_peak"], D["ileg_R_peak"]], 1).max()),
        h_std_mm=float(D["h"].std() * 1000),
        tau_leg_rms=float(np.sqrt(np.mean(np.stack([D[f"tau_{i}"] for i in (0, 1, 3, 4)]) ** 2))),
    )


def chart(L, R, names, width):
    """畫底部曲線 (指令 / 左 / 右), 回傳 RGB 影像與 t → 像素 x 的換算"""
    fig, ax = plt.subplots(3, 1, figsize=(width / 100, 4.6), dpi=100, sharex=True)
    for D, c, n in ((L, "#888888", names[0]), (R, "#1f77e8", names[1])):
        ax[0].plot(D["t"], D["vx"], c, lw=1.5, label=n)
        ax[1].plot(D["t"], D["wz"], c, lw=1.5, label=n)
        ax[2].plot(D["t"], D["ileg_L_peak"] + D["ileg_R_peak"], c, lw=1.0, label=n)
    ax[0].plot(L["t"], L["cmd_vx"], "k--", lw=1, label="指令")
    ax[1].plot(L["t"], L["cmd_wz"], "k--", lw=1)
    for i, y in enumerate(["vx m/s", "wz rad/s", "母線電流 A"]):
        ax[i].set_ylabel(y, fontsize=9)
        ax[i].grid(alpha=0.3)
        ax[i].tick_params(labelsize=8)
    ax[0].legend(loc="upper right", ncol=3, fontsize=8)
    ax[2].set_xlabel("時間 (s)", fontsize=9)
    ax[2].set_xlim(0, L["t"][-1])
    fig.tight_layout(pad=0.4)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    H = img.shape[0]
    x0 = ax[0].transData.transform((0, 0))[0]
    x1 = ax[0].transData.transform((1, 0))[0]
    ytop = H - ax[0].get_window_extent().y1
    ybot = H - ax[2].get_window_extent().y0
    plt.close(fig)
    return img, (lambda t: int(round(x0 + (x1 - x0) * t))), int(ytop), int(ybot)


def label(img, text, color):
    font = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", 26)
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im, "RGBA")
    w = im.width
    dr.rectangle([w - 230, 0, w, 40], fill=color + (200,))
    dr.text((w - 220, 4), text, font=font, fill=(255, 255, 255, 255))
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="rl_v1_walk")
    ap.add_argument("--left", default=None, help="左邊的評估資料夾 (預設 runs/<run>/eval_lqr)")
    ap.add_argument("--right", default=None, help="右邊的評估資料夾 (預設 runs/<run>/eval)")
    ap.add_argument("--left-name", default="LQR 基準")
    ap.add_argument("--right-name", default="RL 策略")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run = os.path.join(HERE, "runs", a.run)
    dl = a.left or os.path.join(run, "eval_lqr")
    dr = a.right or os.path.join(run, "eval")
    out = a.out or os.path.join(run, "compare")
    os.makedirs(out, exist_ok=True)
    names = (a.left_name, a.right_name)
    L, R = load(os.path.join(dl, "eval.csv")), load(os.path.join(dr, "eval.csv"))

    res = dict(names=names, total=dict(lqr=totals(L), rl=totals(R)),
               segments=[dict(lqr=l, rl=r) for l, r in zip(seg_metrics(L), seg_metrics(R))])
    with open(os.path.join(out, "compare.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 疊圖
    fig, ax = plt.subplots(4, 1, figsize=(13, 11), sharex=True)
    for D, c, n in ((L, "#888888", names[0]), (R, "#1f77e8", names[1])):
        ax[0].plot(D["t"], D["vx"], c, lw=1.6, label=n)
        ax[1].plot(D["t"], D["wz"], c, lw=1.6, label=n)
        ax[2].plot(D["t"], D["h"] * 1000, c, lw=1.2, label=n)
        ax[3].plot(D["t"], D["ileg_L"] + D["ileg_R"], c, lw=1.0, label=n)
    ax[0].plot(L["t"], L["cmd_vx"], "k--", lw=1, label="指令")
    ax[1].plot(L["t"], L["cmd_wz"], "k--", lw=1, label="指令")
    for i, y in enumerate(["vx (m/s)", "wz (rad/s)", "髖高 (mm)", "全機母線電流 (A)"]):
        ax[i].set_ylabel(y)
        ax[i].grid(alpha=0.3)
        for s in SCRIPT[:-1]:
            ax[i].axvline(s[0], color="#ddd", lw=0.8, zorder=0)
    for s in SCRIPT[:-1]:
        ax[0].text(s[0] + 0.1, ax[0].get_ylim()[1] * 0.92, s[3], fontsize=8, color="#666")
    ax[0].legend(loc="upper right", ncol=3)
    ax[3].set_xlabel("時間 (s)")
    tl, tr = res["total"]["lqr"], res["total"]["rl"]
    fig.suptitle(f"{names[0]} vs {names[1]} — vx RMSE {tl['vx_rmse']:.3f} → {tr['vx_rmse']:.3f} m/s, "
                 f"wz RMSE {tl['wz_rmse']:.3f} → {tr['wz_rmse']:.3f} rad/s, "
                 f"耗能 {tl['energy_Wh']:.2f} → {tr['energy_Wh']:.2f} Wh / 37 s")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "compare.png"), dpi=110)

    # 合併影片: 上 = 左右機器人, 下 = 即時曲線 + 時間游標
    cl, cr = cv2.VideoCapture(os.path.join(dl, "eval.mp4")), cv2.VideoCapture(os.path.join(dr, "eval.mp4"))
    fps = cl.get(cv2.CAP_PROP_FPS)
    vw, gif, k = None, [], 0
    bg = None
    while True:
        ok1, f1 = cl.read()
        ok2, f2 = cr.read()
        if not (ok1 and ok2):
            break
        f1 = label(cv2.cvtColor(f1, cv2.COLOR_BGR2RGB), names[0], (90, 90, 90))
        f2 = label(cv2.cvtColor(f2, cv2.COLOR_BGR2RGB), names[1], (30, 110, 220))
        top = np.hstack([f1, np.full((f1.shape[0], 6, 3), 255, np.uint8), f2])
        if bg is None:
            bg, tx, ytop, ybot = chart(L, R, names, top.shape[1])
            if bg.shape[1] != top.shape[1]:
                bg = cv2.resize(bg, (top.shape[1], bg.shape[0]))
        bot = bg.copy()
        x = tx(k / fps)
        cv2.line(bot, (x, ytop), (x, ybot), (220, 40, 40), 2)
        fr = np.vstack([top, bot])
        if vw is None:
            vw = cv2.VideoWriter(os.path.join(out, "compare.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                 (fr.shape[1], fr.shape[0]))
        vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        if k % 6 == 0:
            g = cv2.resize(fr, (640, fr.shape[0] * 640 // fr.shape[1]), interpolation=cv2.INTER_AREA)
            gif.append(Image.fromarray(g).convert("P", palette=Image.ADAPTIVE, colors=40))
        k += 1
    vw.release()
    gif[0].save(os.path.join(out, "compare_small.gif"), save_all=True, append_images=gif[1:], duration=240, loop=0,
                optimize=True)
    print(json.dumps(res["total"], ensure_ascii=False, indent=1))
    for s in res["segments"]:
        l, r = s["lqr"], s["rl"]
        print(f"{l['seg']:8s} 穩定 {l['settle_s']} / {r['settle_s']}  穩態 vx {l['vx_ss']:.3f}/{r['vx_ss']:.3f}  wz {l['wz_ss']:.3f}/{r['wz_ss']:.3f}")
    print("->", out)


if __name__ == "__main__":
    main()
