"""訓練過程影片: 每個 checkpoint (每 100 萬步) 錄一段原地跳, 存到 runs/<name>/videos/, 看策略怎麼一步步變。

每段影片 (約 8 s, 1280×720): 三次原地跳 + 即時量表 (膝扭力 / 連桿力 / 單輪力, 標出軟上限與硬上限) + 每次跳的頂點高度。
另外更新 videos/index.md (每個 checkpoint 一列: 頂點、峰值、跌倒), 方便對照。

    python progress_video.py --run runs/exp_jump_real --watch          # 訓練中: 有新 checkpoint 就錄, 訓練結束後錄 model_last 收尾
    python progress_video.py --run runs/exp_jump_real                  # 補錄所有還沒錄的 checkpoint
    python progress_video.py --run runs/exp_jump_real --extra 起點=runs/rl_v2_jump/model_last.zip

train.py 正式訓練 (≥ 100 萬步、跳躍任務) 會自動在背景啟動 --watch。
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import hw  # noqa: E402
R_CRANK, PSI0 = hw.R_CRANK, hw.PSI0_DEG
FONT = r"C:\Windows\Fonts\msjh.ttc"
W, H = 1280, 720


def _ckpt_steps(p):
    m = re.search(r"model_(\d+)k\.zip$", p)
    return int(m.group(1)) if m else None


def record(model, run_dir, vn, label, out_mp4, sub="", mix=False):
    import cv2
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    import bench
    import biped_env as be
    import jump_env as je
    cfg = be.load_cfg(run_dir)
    real = bool(cfg.get("real"))
    hr = cfg.get("h_range") or ([0.03, 0.06] if real else [0.04, 0.12])
    m_ = re.search(r"exp_jump_(\d+)cm", os.path.basename(os.path.normpath(run_dir)))
    h_stage = int(m_.group(1)) / 100.0 if m_ else hr[1]           # 階段高度 (exp_jump_15cm → 15 cm)
    # 預設 = 三次都跳該階段高度 (純 15 cm 跳躍影片, 使用者要求); --mix = 舊的 低 / 中 / 高
    hs = [hr[0], (hr[0] + hr[1]) / 2, hr[1]] if mix else [h_stage] * 3
    t_jump = [75, 175, 275]
    env = je.JumpEnv(seed=0, stairs=0.0, push=False, randomize=False, visual=True, real=real, tq_cap=cfg.get("tq_cap"))
    brg = hw.bearing_of(cfg)
    CPL_W = float(cfg.get("cpl_soft", hw.BEARINGS[brg]["warn"]))   # 連桿注意線 (依軸承)
    CPL_L = hw.BEARINGS[brg]["lim"]
    cap_txt = f"  腿扭力上限 {cfg['tq_cap']:.0f} N·m" if cfg.get("tq_cap") else ""
    env.trigger_fn = lambda e: hs[t_jump.index(e.t)] if e.t in t_jump else None
    ctrl = bench.RLCtrl(model, run_dir=run_dir, vn=vn)
    obs, _ = env.reset(seed=0)
    ctrl.reset(env)
    env.fixed_cmd, env.cmd = (0.0, 0.0), np.array([0.0, 0.0])
    m = env.m
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, W), max(m.vis.global_.offheight, H)
    rend = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation = 2.3, -10
    kq = [m.jnt_qposadr[m.joint(n).id] for n in ("knee_L", "knee_R")]
    F1, F2, F3 = ImageFont.truetype(FONT, 34), ImageFont.truetype(FONT, 22), ImageFont.truetype(FONT, 18)
    # 量表: (名稱, 軟上限, 硬上限/額定, 滿格)
    gauges = [("膝/髖扭力 N·m", hw.LEG_TQ_SOFT, hw.LEG_TQ_PEAK, 120), ("連桿力 N", CPL_W, CPL_L, 4000),
              ("單輪力 N", hw.WHEEL_FN_RATED, hw.WHEEL_FN_PEAK, 1400)]
    pk = np.zeros(3)
    jumps, cur, fell = [], None, False
    frames = []
    yaw_s = None
    for k in range(int(7.5 * 50)):
        obs, r, term, trunc, info = env.step(ctrl.act(obs))
        tau = info["tau"]
        knee = np.degrees([env.d.qpos[i] for i in kq])
        f_cpl = np.abs(tau[[1, 4]]) / (R_CRANK * np.maximum(np.abs(np.sin(np.radians(knee + PSI0))), 0.05))
        val = np.array([np.abs(tau[[0, 1, 3, 4]]).max(), f_cpl.max(), info["wheel_fn"].max()])
        pk = np.maximum(pk, val)
        if env.j_t == 1:
            cur = dict(h=env.h_cmd, c=0.0)
            jumps.append(cur)
        if cur is not None and info.get("air"):
            cur["c"] = max(cur["c"], float(info["clear"]))
        if k % 2 == 0:
            q = env.d.qpos[3:7]
            yaw = np.degrees(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))
            yaw_s = yaw if yaw_s is None else yaw_s + 0.1 * ((yaw - yaw_s + 180) % 360 - 180)
            cam.azimuth = yaw_s + 90                                  # 正側面: 看得到蹲深與離地
            cam.lookat[:] = [env.d.qpos[0], env.d.qpos[1], 0.45]
            rend.update_scene(env.d, cam)
            im = Image.fromarray(rend.render())
            d = ImageDraw.Draw(im, "RGBA")
            d.rectangle([0, 0, W, 84], fill=(0, 0, 0, 170))
            d.text((20, 6), label, font=F1, fill=(255, 255, 255))
            d.text((20, 50), sub + cap_txt, font=F3, fill=(210, 210, 210))
            d.text((W - 170, 10), f"t = {env.d.time:4.1f} s", font=F2, fill=(255, 230, 150))
            # 量表 (右下)
            x0, y0 = W - 430, H - 210
            d.rectangle([x0 - 16, y0 - 14, W - 10, H - 10], fill=(0, 0, 0, 150))
            for i, (nm, soft, hard, full) in enumerate(gauges):
                y = y0 + i * 64
                d.text((x0, y), f"{nm}  {val[i]:5.0f}  (峰 {pk[i]:.0f})", font=F3, fill=(255, 255, 255))
                bx, by, bw, bh = x0, y + 26, 380, 16
                d.rectangle([bx, by, bx + bw, by + bh], fill=(60, 60, 60, 220))
                f = min(val[i] / full, 1.0)
                col = (80, 200, 120) if val[i] <= soft else ((240, 180, 60) if val[i] <= hard else (230, 70, 60))
                d.rectangle([bx, by, bx + int(bw * f), by + bh], fill=col + (255,))
                for lim, c in ((soft, (255, 230, 120)), (hard, (255, 90, 90))):
                    xx = bx + int(bw * lim / full)
                    d.line([xx, by - 4, xx, by + bh + 4], fill=c, width=3)
            # 跳躍結果 (左下)
            d.rectangle([10, H - 40 - 30 * max(len(jumps), 1), 330, H - 10], fill=(0, 0, 0, 150))
            for i, j in enumerate(jumps):
                d.text((22, H - 36 - 30 * (len(jumps) - i)), f"跳 {i + 1}: 目標 {j['h'] * 100:.1f} cm → {j['c'] * 100:.1f} cm",
                       font=F2, fill=(255, 255, 255))
            frames.append(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR))
        if term:
            fell = True
            break
    rend.close()
    tmp = out_mp4 + ".tmp.mp4"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))
    for f in frames + [frames[-1]] * 25:
        vw.write(f)
    vw.release()
    ff = shutil.which("ffmpeg")
    if ff and subprocess.run([ff, "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                              "-crf", "24", out_mp4]).returncode == 0:
        os.remove(tmp)
    else:
        os.replace(tmp, out_mp4)
    return dict(label=label, file=os.path.basename(out_mp4), fell=fell,
                jumps=[(round(j["h"] * 100, 1), round(j["c"] * 100, 1)) for j in jumps],
                tau_peak=round(float(pk[0]), 1), coupler_peak=round(float(pk[1])), wheel_peak=round(float(pk[2])))


def write_index(vdir, rows):
    rows = sorted(rows, key=lambda r: r.get("steps", -1))
    md = ["# 訓練過程影片\n", "每列 = 一個 checkpoint 的原地跳 ×3, 三次都跳該階段高度 (名目環境, 無推擾); 上限: 扭力 軟 60 / 硬 96 N·m、連桿 軟上限 (HK1012 2267 / GE 10 C 3000) / 過載 3400 N、輪 額定 500 / 峰值 1000 N\n",
          "| 影片 | 步數 | 跳躍 目標→頂點 (cm) | 扭力峰值 N·m | 連桿峰值 N | 輪力峰值 N | 跌倒 |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        js = ", ".join(f"{a}→{b}" for a, b in r["jumps"])
        st = "完成" if r.get("steps", -1) >= 10 ** 9 else (f"{r['steps'] / 1000:.1f}M" if r.get("steps", -1) >= 0 else "起點")
        md.append(f"| [{r['label']}]({r['file']}) | {st} | {js} | {r['tau_peak']} | {r['coupler_peak']} | {r['wheel_peak']} | {'是' if r['fell'] else ''} |")
    open(os.path.join(vdir, "index.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(rows, open(os.path.join(vdir, "index.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--extra", action="append", default=[], help="名稱=模型路徑 (例如訓練起點)")
    ap.add_argument("--mix", action="store_true", help="三次跳 低 / 中 / 高 (舊版); 預設三次都跳階段高度")
    ap.add_argument("--redo", nargs="*", default=None, help="重錄這些影片檔 (例 zz_final.mp4); 不給檔名 = 全部重錄")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    run = os.path.abspath(a.run)
    name = os.path.basename(run)
    vdir = os.path.join(run, "videos")
    os.makedirs(vdir, exist_ok=True)
    ip = os.path.join(vdir, "index.json")
    rows = json.load(open(ip, encoding="utf-8")) if os.path.exists(ip) else []
    if a.redo is not None:                          # 重錄: 從索引拿掉 → 下面會重新錄
        rows = [r for r in rows if a.redo and r["file"] not in a.redo]
    done = {r["file"] for r in rows}

    def one(model, label, fname, steps, vn=None):
        if fname in done:
            return
        try:
            r = record(model, run, vn or os.path.join(run, "vecnorm.pkl"), label, os.path.join(vdir, fname),
                       sub=f"{name}  {os.path.relpath(model, HERE)}", mix=a.mix)
        except Exception as e:                      # checkpoint 寫到一半等情況: 下一輪再試
            print("錄影失敗", fname, e, flush=True)
            return
        r["steps"] = steps
        rows.append(r)
        done.add(fname)
        write_index(vdir, rows)
        print(f"→ {fname}  跳 {r['jumps']}  扭力 {r['tau_peak']} 連桿 {r['coupler_peak']} 輪 {r['wheel_peak']}"
              f"{'  跌倒' if r['fell'] else ''}", flush=True)

    for ex in a.extra:
        nm, p = ex.split("=", 1)
        p = os.path.abspath(p)
        one(p, f"{nm}", f"00_{nm}.mp4", -1, vn=os.path.join(os.path.dirname(p), "vecnorm.pkl"))
    while True:
        for p in sorted(glob.glob(os.path.join(run, "checkpoints", "model_*k.zip")), key=_ckpt_steps):
            s = _ckpt_steps(p)
            vn = os.path.join(run, "checkpoints", f"vecnorm_{s}k.pkl")
            one(p, f"{s / 1000:.1f}M 步", f"{s:06d}k.mp4", s, vn=vn if os.path.exists(vn) else None)
        log = os.path.join(run, "train.log")
        finished = os.path.exists(log) and "done ->" in open(log, encoding="utf-8", errors="ignore").read()
        if finished or not a.watch:
            if finished:
                one(os.path.join(run, "model_last.zip"), "訓練完成 (model_last)", "zz_final.mp4", 10 ** 9)
            break
        time.sleep(60)


if __name__ == "__main__":
    main()
