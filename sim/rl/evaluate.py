"""評估訓練好的策略: 固定指令序列 (前進 / 後退 / 左轉 / 右轉 / 邊走邊轉), 記錄追蹤、扭力、電流。

    python evaluate.py                         # 用 runs/rl_v1_walk/model_last.zip
    python evaluate.py --run rl_v1_walk --video    # 另存 MP4 + GIF (MuJoCo 離屏渲染)
    python evaluate.py --view                  # 開 MuJoCo 視窗即時看

輸出 runs/<run>/eval/: eval.csv (50 Hz 全紀錄)、summary.json (每顆馬達 / 每腿電流統計)、
                      tracking.png、currents.png、(eval.mp4、eval.gif)
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

import motor_model as mm  # noqa: E402
from biped_env import BipedWheelEnv  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# (起始秒, vx m/s, wz rad/s, 說明)
SCRIPT = [(0, 0.0, 0.0, "站立"), (3, 0.5, 0.0, "前進 0.5"), (7, 1.0, 0.0, "前進 1.0"), (11, 0.0, 0.0, "停"),
          (14, -0.6, 0.0, "後退 0.6"), (18, 0.0, 1.0, "原地左轉"), (22, 0.0, -1.0, "原地右轉"),
          (26, 0.6, 0.6, "前進 + 左轉"), (30, 0.6, -0.6, "前進 + 右轉"), (34, 0.0, 0.0, "停"), (37, None, None, "")]
NAMES = ["左髖 RS04", "左膝 RS04", "左輪 RS03", "右髖 RS04", "右膝 RS04", "右輪 RS03"]


def label_at(t):
    cur = SCRIPT[0]
    for s in SCRIPT:
        if s[1] is not None and t >= s[0]:
            cur = s
    return cur[3]


_FONT = None


def overlay(img, lines):
    """在影格左上角疊加中文文字 (指令 / 實際速度 / 電流)"""
    global _FONT
    from PIL import Image, ImageDraw, ImageFont
    if _FONT is None:
        try:
            _FONT = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", 18)
        except OSError:
            _FONT = ImageFont.load_default()
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im, "RGBA")
    dr.rectangle([0, 0, 330, 8 + 24 * len(lines)], fill=(0, 0, 0, 140))
    for i, ln in enumerate(lines):
        dr.text((8, 4 + 24 * i), ln, font=_FONT, fill=(255, 255, 255, 255))
    return np.asarray(im)


def cmd_at(t):
    cur = SCRIPT[0]
    for s in SCRIPT:
        if s[1] is None:
            break
        if t >= s[0]:
            cur = s
    return cur[1], cur[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="rl_v1_walk")
    ap.add_argument("--model", default=None)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--expert", action="store_true", help="改跑 LQR 示範控制器 (基準比較)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rd = os.path.join(HERE, "runs", a.run)
    out = a.out or os.path.join(rd, "eval_lqr" if a.expert else "eval")
    os.makedirs(out, exist_ok=True)

    import biped_env
    biped_env.EP_LEN = 10 ** 9           # 評估序列 37 s, 不要被 20 s 回合長度截斷
    from biped_env import load_cfg
    cfg = load_cfg(os.path.join(HERE, "runs", a.run))
    env = BipedWheelEnv(seed=0, randomize=False, push=False, cmd=(0.0, 0.0), visual=a.video or a.view,
                        a_wheel=cfg.get("a_wheel", 12.0))
    if a.expert:
        venv = DummyVecEnv([lambda: env])            # LQR 不需要觀測正規化
    else:
        venv = VecNormalize.load(os.path.join(rd, "vecnorm.pkl"), DummyVecEnv([lambda: env]))
        venv.training = False
        venv.norm_reward = False
    model = None if a.expert else PPO.load(a.model or os.path.join(rd, "model_last.zip"), device="cpu")
    ex = None
    if a.expert:
        from expert import LQRExpert
        ex = LQRExpert(env)

    obs = venv.reset()
    T_END = SCRIPT[-1][0]
    rows, frames = [], []
    renderer = None
    if a.video:
        renderer = mujoco.Renderer(env.m, 480, 640)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = env.m.body("base_link").id
        cam.distance, cam.elevation, cam.azimuth = 2.6, -15, 140
    viewer = None
    if a.view:
        from mujoco import viewer as mj_viewer   # 不能寫 import mujoco.viewer (會把 mujoco 變成區域變數)
        viewer = mj_viewer.launch_passive(env.m, env.d)
    fell = False
    for k in range(int(T_END * 50)):
        t = k * 0.02
        env.fixed_cmd = cmd_at(t)
        env.cmd = np.array(env.fixed_cmd, float)
        if ex is not None:
            act = ex.act()[None]
        else:
            act, _ = model.predict(obs, deterministic=True)
        obs, _, done, info = venv.step(act)
        info = info[0]
        if done[0]:
            fell = True  # EP_LEN 已設極大, 任何結束都是跌倒終止
            print("episode 結束於", round(t, 2), "s", "跌倒" if fell else "")
            break
        rows.append([t, *env.cmd, info["vx"], info["wz"], info["h"], *info["tau"], *info["i_phase"],
                     *info["p_bus"], *info["i_leg"], *info["i_leg_peak"]])
        if renderer is not None and k % 2 == 0:
            renderer.update_scene(env.d, cam)
            frames.append(overlay(renderer.render(), [
                f"{t:5.1f} s   {label_at(t)}",
                f"指令  vx {env.cmd[0]:+.2f} m/s   wz {env.cmd[1]:+.2f} rad/s",
                f"實際  vx {info['vx']:+.2f} m/s   wz {info['wz']:+.2f} rad/s",
                f"母線電流  左腿 {info['i_leg'][0]:4.1f} A   右腿 {info['i_leg'][1]:4.1f} A"]))
        if viewer is not None:
            viewer.sync()
    R = np.array(rows)
    cols = (["t", "cmd_vx", "cmd_wz", "vx", "wz", "h"] + [f"tau_{i}" for i in range(6)] + [f"iph_{i}" for i in range(6)]
            + [f"pbus_{i}" for i in range(6)] + ["ileg_L", "ileg_R", "ileg_L_peak", "ileg_R_peak"])
    np.savetxt(os.path.join(out, "eval.csv"), R, delimiter=",", header=",".join(cols), comments="", fmt="%.4f")

    t = R[:, 0]
    tau, iph, ileg, ilegpk = R[:, 6:12], R[:, 12:18], R[:, 24:26], R[:, 26:28]
    tau_rms = np.sqrt((tau ** 2).mean(0))
    summ = dict(
        duration_s=float(t[-1]), fell=bool(fell),
        vx_rmse=float(np.sqrt(((R[:, 3] - R[:, 1]) ** 2).mean())), wz_rmse=float(np.sqrt(((R[:, 4] - R[:, 2]) ** 2).mean())),
        motors={n: dict(tau_peak=float(np.abs(tau[:, i]).max()), tau_rms=float(tau_rms[i]),
                        tau_rms_over_rated=float(mm.thermal_ratio(tau_rms)[i]),
                        i_phase_peak=float(iph[:, i].max()), i_phase_rms=float(np.sqrt((iph[:, i] ** 2).mean())))
                for i, n in enumerate(NAMES)},
        legs={s: dict(i_bus_mean=float(ileg[:, j].mean()), i_bus_peak_2ms=float(ilegpk[:, j].max()),
                      i_bus_p99=float(np.percentile(ilegpk[:, j], 99)))
              for j, s in enumerate(("左腿 CH-L", "右腿 CH-R"))},
        total_i_bus_peak=float((ilegpk[:, 0] + ilegpk[:, 1]).max()),
        total_i_bus_mean=float(ileg.sum(1).mean()),
        note="電流 = 由模擬扭力 / 轉速經 motor_model.py 估算 (Kt、相電阻為規格表推估值, 待電源供應器實測校正)")
    json.dump(summ, open(os.path.join(out, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # --- 圖 1: 速度追蹤
    fig, ax = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    ax[0].plot(t, R[:, 1], "k--", lw=1.2, label="指令")
    ax[0].plot(t, R[:, 3], color="#257de0", lw=1.6, label="實際")
    ax[0].set_ylabel("前進速度 vx (m/s)")
    ax[0].legend(loc="upper right", frameon=False)
    ax[1].plot(t, R[:, 2], "k--", lw=1.2)
    ax[1].plot(t, R[:, 4], color="#e8251a", lw=1.6)
    ax[1].set_ylabel("轉向角速度 wz (rad/s)")
    ax[2].plot(t, R[:, 5] * 1000, color="#555", lw=1.4)
    ax[2].set_ylabel("髖高 (mm)")
    ax[2].set_xlabel("時間 (s)")
    for s in SCRIPT[:-1]:
        for x in ax:
            x.axvline(s[0], color="#ddd", lw=0.8, zorder=0)
        ax[0].text(s[0] + 0.1, ax[0].get_ylim()[1] * 0.92, s[3], fontsize=8, color="#666")
    for x in ax:
        x.grid(alpha=0.25)
        x.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{'LQR 基準' if a.expert else 'RL 策略'}速度追蹤 (vx RMSE {summ['vx_rmse']:.3f} m/s, wz RMSE {summ['wz_rmse']:.3f} rad/s)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "tracking.png"), dpi=150)

    # --- 圖 2: 扭力與電流
    fig, ax = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    colors = ["#257de0", "#e8251a", "#2a9d55"]
    for i in range(3):
        ax[0].plot(t, tau[:, i], color=colors[i], lw=1.2, label=NAMES[i])
        ax[0].plot(t, tau[:, i + 3], color=colors[i], lw=1.0, ls="--", label=NAMES[i + 3])
        ax[1].plot(t, iph[:, i], color=colors[i], lw=1.2, label=NAMES[i])
        ax[1].plot(t, iph[:, i + 3], color=colors[i], lw=1.0, ls="--")
    ax[0].set_ylabel("馬達扭力 (N·m)")
    ax[0].legend(ncol=3, fontsize=8, frameon=False, loc="upper right")
    ax[1].set_ylabel("相電流估計 (Apk)")
    ax[2].plot(t, ilegpk[:, 0], color="#257de0", lw=1.0, alpha=0.5)
    ax[2].plot(t, ilegpk[:, 1], color="#e8251a", lw=1.0, alpha=0.5)
    ax[2].plot(t, ileg[:, 0], color="#257de0", lw=1.6, label="左腿 CH-L (20 ms 平均)")
    ax[2].plot(t, ileg[:, 1], color="#e8251a", lw=1.6, label="右腿 CH-R (20 ms 平均)")
    ax[2].axhline(15, color="k", ls=":", lw=1.2)
    ax[2].text(t[0], 15.3, "每腿保險絲 15 A", fontsize=8)
    ax[2].set_ylabel("母線電流估計 (A)")
    ax[2].set_xlabel("時間 (s)")
    ax[2].legend(fontsize=8, frameon=False, loc="upper right")
    for x in ax:
        x.grid(alpha=0.25)
        x.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"扭力與電流估計 (每腿母線峰值 {max(summ['legs'][k]['i_bus_peak_2ms'] for k in summ['legs']):.1f} A, "
                 f"全機平均 {summ['total_i_bus_mean']:.2f} A)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "currents.png"), dpi=150)

    if frames:
        import cv2
        h, w = frames[0].shape[:2]
        vw = cv2.VideoWriter(os.path.join(out, "eval.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
        for f in frames:
            vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        vw.release()
        from PIL import Image
        g = [Image.fromarray(f).resize((400, 300)) for f in frames[::3]]
        g[0].save(os.path.join(out, "eval.gif"), save_all=True, append_images=g[1:], duration=120, loop=0)
    print(json.dumps({k: summ[k] for k in ("duration_s", "fell", "vx_rmse", "wz_rmse", "legs", "total_i_bus_peak",
                                           "total_i_bus_mean")}, ensure_ascii=False, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
