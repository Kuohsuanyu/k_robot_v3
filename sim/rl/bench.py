"""耐推 / 自平衡測試平台: LQR vs RL, 同一組擾動逐級加大, 找出各自撐住的極限。

所有控制器都是「盲」的 (沒有地形感知): RL 只看 IMU + 馬達回授; LQR 讀模擬的真實重心 / 速度
(等於完美狀態估測, 對 LQR 有利)。地形只當作擾動。

用法:
  python bench.py --models lqr runs/rl_v1_walk/model_last.zip           # 跑全部場景 → runs/bench/<tag>/
  python bench.py --models lqr runs/rl_v1_walk/model_last.zip --video   # 另外把每個場景的關鍵等級做成並排影片
輸出: bench.json、bench.png (各場景極限長條圖)、bench.md (表格)、bench.mp4 (並排總集)
"""
import argparse
import json
import math
import multiprocessing
import os
import pickle
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import biped_env as be  # noqa: E402
from expert import LQRExpert  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
be.EP_LEN = 10 ** 9


# ---------------------------------------------------------------- 控制器
class RLCtrl:
    """RL 策略: 只看 IMU + 馬達回授 (觀測正規化用訓練時的 vecnorm.pkl)。
    模型若用 proprio.py 的歷史觀測 / 特權資訊訓練 (env_cfg.json 的 hist / priv), 這裡自己組歷史,
    特權欄位填 0 (actor 會把它們遮掉, 實機一樣這樣部署)。"""

    def __init__(self, path, run_dir=None, vn=None):
        """run_dir / vn: 載入 checkpoints/ 裡的舊模型時, 指定 env_cfg.json 所在資料夾與對應的 vecnorm 檔"""
        from stable_baselines3 import PPO
        from proprio import N_PRIV, N_PROP, HistBuilder
        self.model = PPO.load(path, device="cpu")
        rd = run_dir or os.path.dirname(os.path.abspath(path))
        if vn is None and os.path.basename(path).startswith("model_best") and os.path.exists(os.path.join(rd, "vecnorm_best.pkl")):
            vn = os.path.join(rd, "vecnorm_best.pkl")          # train.py 存的最佳模型配自己的觀測正規化
        vn = vn or os.path.join(rd, "vecnorm.pkl")
        with open(vn, "rb") as f:
            v = pickle.load(f)
        self.mean, self.var, self.clip = v.obs_rms.mean, v.obs_rms.var, v.clip_obs
        self.eps = getattr(v, "epsilon", 1e-8)
        cfg = be.load_cfg(rd)
        self.a_wheel = cfg.get("a_wheel", be.A_WHEEL)
        self.hb = HistBuilder(cfg.get("hist", 1))
        self.n_priv = N_PRIV if cfg.get("priv") else 0
        self.n_base = self.mean.shape[0] - self.n_priv - (self.hb.k - 1 if self.hb.k > 1 else 0) * N_PROP

    def reset(self, env):
        env.wheel_unclipped = False
        env.a_wheel = self.a_wheel
        self.env = env
        self.hb.reset()

    def act(self, obs):
        n = self.n_base                        # 走路模型 26 維; 跳躍 / 地形模型 28 維 (多的是跳躍指令)
        if obs.shape[0] < n:
            obs = np.concatenate([obs, np.zeros(n - obs.shape[0], np.float32)])
        o = self.hb(obs[:n])
        if self.n_priv:
            o = np.concatenate([o, np.zeros(self.n_priv, np.float32)])
        o = np.clip((o - self.mean) / np.sqrt(self.var + self.eps), -self.clip, self.clip)
        a, _ = self.model.predict(o.astype(np.float32), deterministic=True)
        return a


def real_state_fn(env):
    """實機拿得到的 LQR 狀態: 重心用「標稱質量」+ 關節運動學推算 (不知道負重), 速度用輪編碼器 × 半徑 (打滑會錯)"""
    m = env.m
    wl, wr = m.body("wheel_L").id, m.body("wheel_R").id
    root = m.body_rootid[wl]
    robot = [b for b in range(1, m.nbody) if m.body_rootid[b] == root]
    m_nom = np.array([m.body_mass[b] for b in robot])
    m_nom[robot.index(env.base_id)] = env.base_mass0
    r_wheel = float(m.geom_size[[g for g in range(m.ngeom) if m.geom_bodyid[g] == wl and m.geom_type[g] == 5][0], 0])
    vel = np.zeros(6)

    def fn(m, d):
        axle = 0.5 * (d.xpos[wl] + d.xpos[wr])
        q = d.qpos[3:7]
        yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        axis = np.array([-math.sin(yaw), math.cos(yaw), 0.0])          # 輪軸 (左)
        com = (m_nom[:, None] * d.xipos[robot]).sum(0) / m_nom.sum()
        dx = com - axle
        phi = math.atan2(dx @ fwd, dx[2])
        xd = 0.0
        for b in (wl, wr):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, vel, 0)
            xd += 0.5 * (vel[:3] @ axis) * r_wheel                   # 純滾動假設 v = ω × r
        w = d.qvel[3:6]
        return phi, xd, w[1], yaw, w[2]
    return fn


class LQRCtrl:
    """LQR 用扭力模式 (輪扭力只受 RS03 扭力-轉速曲線限制, 不受 RL 動作空間的限制)。
    real=False: 讀模擬真實重心 / 速度 (理想狀態, 理論上限); real=True: 實機感測版 (標稱質量、輪編碼器速度)"""

    def __init__(self, real=False):
        self.real = real

    def reset(self, env):
        env.wheel_unclipped = True
        env.a_wheel = be.A_WHEEL
        self.ex = LQRExpert(env, real_state_fn(env) if self.real else None)

    def act(self, obs):
        return self.ex.act()


# ---------------------------------------------------------------- 場景
# 每個場景: name, 單位, 等級列表, setup(env, lv) -> dict(cmd=fn(t), T=秒, goal_x=可選)
def _push(direction, t0=1.0, dur=0.2, dz=0.3, moving=0.0):
    def setup(env, F):
        Fv = np.array(direction, float) * F
        t = t0 + env.bench_jit
        env.force_sched = [(int(round(t * 50)), int(round((t + dur) * 50)), Fv, dz)]
        return dict(cmd=lambda t: (moving, 0.0), T=6.0)
    return setup


def _impulse(env, dv):
    return dict(cmd=lambda t: (0.0, 0.0), T=6.0, kick=(1.0 + env.bench_jit, dv))


def _payload(env, kg):
    env.m.body_mass[env.base_id] = env.base_mass0 + kg
    return dict(cmd=lambda t: (1.0, 0.0) if 1 <= t < 4 else (0.0, 0.0), T=8.0, settle=0.8)


def _drop(env, h):
    env.d.qpos[2] += h
    mujoco.mj_forward(env.m, env.d)
    return dict(cmd=lambda t: (0.0, 0.0), T=5.0)


def _bump(env, h):
    env.set_obstacles([("bump", 1.5, 0.0, 0.0, h)])
    return dict(cmd=lambda t: (0.6, 0.0), T=8.0, goal_x=3.0)


def _bump_one(env, h):
    env.set_obstacles([("bump", 1.5, be.BUMP_L + 0.06, 0.0, h)])   # 只有左輪壓到
    return dict(cmd=lambda t: (0.6, 0.0), T=8.0, goal_x=3.0)


def _step_down(env, h):
    env.set_obstacles([("plat", 0.2 - be.PLAT_HX, 0.0, 0.0, h)])   # 機器人站在平台上, 前緣 x = 0.2
    env.d.qpos[2] += h
    mujoco.mj_forward(env.m, env.d)
    return dict(cmd=lambda t: (0.6, 0.0), T=8.0, goal_x=2.0)


def _step_up(env, h):
    env.set_obstacles([("plat", 0.8 + be.PLAT_HX, 0.0, 0.0, h)])   # 台階前緣 x = 0.8
    return dict(cmd=lambda t: (0.6, 0.0), T=8.0, goal_x=1.6)


def _slope(env, deg):
    env.set_obstacles([("ramp", 0.6, 0.0, 0.0, math.radians(deg))])
    return dict(cmd=lambda t: (0.5, 0.0), T=10.0, goal_x=3.5)


def _friction(env, mu):
    env.m.geom_friction[env.floor, 0] = mu
    return dict(cmd=lambda t: (1.0, 0.0) if 1 <= t < 4 else (0.0, 0.0), T=8.0)


def _delay(env, ms):
    env.delay_sub = int(round(ms / 2))
    k0 = int(round((1.0 + env.bench_jit) * 50))
    env.force_sched = [(k0, k0 + 10, np.array([100.0, 0, 0]), 0.3)]
    return dict(cmd=lambda t: (0.0, 0.0), T=6.0)


def _imu_bias(env, deg):
    env.imu_bias = math.radians(deg)
    return dict(cmd=lambda t: (0.0, 0.0), T=8.0, max_drift=0.2)


# 等級範圍 = 日常會遇到的程度 (2026-12-10 下修; 舊版推到 700 N、落下 60 cm、負重 20 kg, 輪子與結構都扛不住)
SCEN = [
    ("前推 (0.2 s)", "N", list(range(25, 201, 25)), _push((1, 0, 0))),
    ("後推 (0.2 s)", "N", list(range(25, 201, 25)), _push((-1, 0, 0))),
    ("側推 (0.2 s)", "N", list(range(25, 151, 25)), _push((0, 1, 0))),
    ("行進中迎面推", "N", list(range(25, 201, 25)), _push((-1, 0, 0), t0=2.0, moving=0.8)),
    ("撞擊 (瞬間速度)", "m/s", [0.1 * i for i in range(1, 11)], _impulse),
    ("負重", "kg", [0, 2, 4, 6, 8, 10], _payload),
    ("落下", "cm", [2, 4, 6, 8, 10, 15, 20], _drop),
    ("凸塊 (雙輪)", "cm", list(range(1, 11)), _bump),
    ("凸塊 (單輪)", "cm", list(range(1, 11)), _bump_one),
    ("台階下", "cm", [2.5 * i for i in range(1, 9)], _step_down),
    ("台階上", "cm", [1, 2, 3, 4, 5, 6, 8, 10, 12], _step_up),
    ("斜坡上行", "°", [2.5 * i for i in range(0, 9)], _slope),
    ("低摩擦 (急加減速)", "μ", [1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1], _friction),
    ("致動延遲 + 推 100 N", "ms", list(range(0, 21, 2)), _delay),
    ("IMU 俯仰偏移", "°", list(range(0, 11)), _imu_bias),
]


def to_si(unit, lv):
    return lv / 100.0 if unit == "cm" else lv


def run(env, ctrl, setup, lv, render=None, cam=None, title="", trial=0):
    """trial 0: 擾動在標準時間點; trial ≥ 1: 換感測雜訊種子 + 擾動時間點錯開 0–0.4 s (避開「剛好碰到好/壞相位」)"""
    env.reset(seed=1000 + trial)
    env.bench_jit = 0.0 if trial == 0 else float(np.random.default_rng(trial).uniform(0.0, 0.4))
    env.force_sched, env.delay_sub, env.imu_bias = [], 0, 0.0
    env.m.body_mass[env.base_id] = env.base_mass0
    env.m.geom_friction[env.floor, 0] = 1.0
    if env.terrain:
        env.set_obstacles([])
    sc = setup(env, lv)
    ctrl.reset(env)
    obs = env._obs()
    T = sc["T"]
    fell, ipk, fnpk, frames = False, 0.0, 0.0, []
    xs = []
    for k in range(int(T * 50)):
        t = k * 0.02
        env.fixed_cmd = sc["cmd"](t)
        env.cmd = np.array(env.fixed_cmd, float)
        if "kick" in sc and k == int(round(sc["kick"][0] * 50)):
            env.d.qvel[0] += sc["kick"][1]
        obs, _, te, _, info = env.step(ctrl.act(obs))
        ipk = max(ipk, float(info["i_leg_peak"].max()))
        if t >= sc.get("settle", 0.0):               # 負重測試: 質量在 t=0 瞬間加上去 (實際是慢慢放), 落定期不算
            fnpk = max(fnpk, float(info["wheel_fn"].max()))
        xs.append(float(env.d.qpos[0]))
        if render is not None and k % 2 == 0:
            render.update_scene(env.d, cam)
            frames.append(_overlay(render.render(), [title, f"{t:4.1f} s   每腿電流 {info['i_leg'][0]:4.1f} / {info['i_leg'][1]:4.1f} A"]))
        if te:
            fell = True
            if render is not None:      # 倒了再多錄 0.6 s
                for _ in range(15):
                    mujoco.mj_step(env.m, env.d)
                    render.update_scene(env.d, cam)
                    frames.append(_overlay(render.render(), [title, "跌倒"], red=True))
            break
    ok = not fell
    why = "跌倒" if fell else ""
    if ok and "goal_x" in sc and xs[-1] < sc["goal_x"]:
        ok, why = False, "卡住"
    if ok and "max_drift" in sc and abs(np.mean(np.diff(xs[-100:])) / 0.02) > sc["max_drift"]:
        ok, why = False, "漂走"
    if ok and fnpk > be.WHEEL_FN_PEAK:
        ok, why = False, "輪過載"
    return dict(ok=ok, why=why, i_peak=ipk, fn_peak=fnpk), frames


_FONT = {}


def _font(sz):
    if sz not in _FONT:
        _FONT[sz] = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", sz)
    return _FONT[sz]


def _overlay(img, lines, red=False):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im, "RGBA")
    dr.rectangle([0, 0, 360, 8 + 26 * len(lines)], fill=(160, 20, 20, 170) if red else (0, 0, 0, 140))
    for i, ln in enumerate(lines):
        dr.text((8, 4 + 26 * i), ln, font=_font(20), fill=(255, 255, 255, 255))
    return np.asarray(im)


def _label(img, text, color):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im, "RGBA")
    w = im.width
    dr.rectangle([w - 200, 0, w, 40], fill=color + (210,))
    dr.text((w - 190, 4), text, font=_font(26), fill=(255, 255, 255, 255))
    return np.asarray(im)


def _make_ctrl(m):
    if m == "lqr":
        return LQRCtrl()
    if m == "lqr_real":
        return LQRCtrl(real=True)
    return RLCtrl(os.path.join(HERE, m) if not os.path.isabs(m) else m)


_W = {}


def _job(arg):
    """平行工作: 一個 (場景, 控制器) 跑完所有等級 × trials; 連續兩級都沒過就提早結束"""
    sname, n, m, trials = arg
    import torch
    torch.set_num_threads(1)
    if "env" not in _W:
        _W["env"] = be.BipedWheelEnv(seed=0, randomize=False, push=False, terrain=True)
    if m not in _W:
        _W[m] = _make_ctrl(m)
    env, c = _W["env"], _W[m]
    unit, levels, setup = next((u, lv, f) for s_, u, lv, f in SCEN if s_ == sname)
    need = math.ceil(0.8 * trials)
    out, bad = [], 0
    for lv in levels:
        if bad >= 2:
            out.append([dict(ok=False, why="", i_peak=0.0, fn_peak=0.0)] * trials)
            continue
        rl, nfail = [], 0
        for t in range(trials):
            r = run(env, c, setup, to_si(unit, lv), trial=t)[0]
            rl.append(r)
            nfail += not r["ok"]
            if nfail > trials - need:          # 已確定不過, 剩下的不用跑
                break
        rl += [dict(ok=False, why="", i_peak=0.0, fn_peak=0.0)] * (trials - len(rl))
        out.append(rl)
        bad = bad + 1 if sum(r["ok"] for r in rl) < need else 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["lqr", "runs/rl_v1_walk/model_last.zip"])
    ap.add_argument("--names", nargs="+", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--only", default=None, help="只跑名稱含此字串的場景")
    ap.add_argument("--trials", type=int, default=5, help="每個等級重複次數 (≥ 80%% 成功才算通過)")
    ap.add_argument("--procs", type=int, default=14)
    ap.add_argument("--clips", nargs="+", default=None,
                    help='只做精華 GIF, 不跑測試: 例如 "台階下=10" "IMU=3" (場景名關鍵字=等級), 輸出 highlight.gif')
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    names = a.names or [({"lqr": "LQR 理想", "lqr_real": "LQR 實機"}.get(m) or
                         os.path.basename(os.path.dirname(os.path.abspath(m)))) for m in a.models]
    ctrls = [_make_ctrl(m) for m in a.models] if a.video else None
    tag = a.tag or "_vs_".join(names)
    out = os.path.join(HERE, "runs", "bench", tag)
    os.makedirs(out, exist_ok=True)
    if a.clips:
        make_highlight(names, [_make_ctrl(m) for m in a.models], a.clips, out)
        return
    scen = [s for s in SCEN if a.only is None or a.only in s[0]]
    jobs = [(sname, n, m, a.trials) for sname, *_ in scen for n, m in zip(names, a.models)]
    need = math.ceil(0.8 * a.trials)
    with multiprocessing.Pool(min(a.procs, len(jobs))) as pool:
        out_jobs = pool.map(_job, jobs, chunksize=1)
    res = {}
    for (sname, n, _, _), rr in zip(jobs, out_jobs):
        unit, levels = next((u, lv) for s_, u, lv, _ in SCEN if s_ == sname)
        res.setdefault(sname, dict(unit=unit, levels=levels, trials=a.trials, runs={}))
        succ = [sum(r["ok"] for r in rl) for rl in rr]
        ok = [k >= need for k in succ]
        best = None
        for lv, o in zip(levels, ok):
            if not o:
                break
            best = lv
        fail = ""
        for o, rl in zip(ok, rr):
            if not o:
                whys = [r["why"] for r in rl if not r["ok"] and r["why"]]
                fail = max(set(whys), key=whys.count) if whys else ""
                break
        res[sname]["runs"][n] = dict(ok=ok, succ=succ, i_peak=[max((r["i_peak"] for r in rl), default=0) for rl in rr],
                                     fn_peak=[max((r["fn_peak"] for r in rl), default=0) for rl in rr],
                                     max_pass=best, fail=fail)
        print(f"{sname:14s} {n:10s} 極限 {best} {unit}  ({fail or '全部通過'})  "
              + " ".join(str(k) for k in succ), flush=True)
    env = be.BipedWheelEnv(seed=0, randomize=False, push=False, terrain=True, visual=a.video) if a.video else None
    with open(os.path.join(out, "bench.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 表格
    md = [f"每個等級跑 {a.trials} 次 (擾動時間點錯開 0–0.4 s), ≥ {need} 次通過才算過關;",
          f"失敗 = 跌倒 / 卡住 / 漂走 / 輪過載 (單輪法向力 20 ms 平均 > {be.WHEEL_FN_PEAK:.0f} N)。等級範圍 = 日常會遇到的程度", "", "| 場景 | 單位 | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for sname, r in res.items():
        cells = []
        for n in names:
            v = r["runs"][n]
            mp = v["max_pass"]
            top = r["levels"][-1]
            s = "—（最低等級就失敗）" if mp is None else (f"**≥ {mp}**（全過）" if mp == top else f"{mp}（{v['fail']}）")
            cells.append(s)
        md.append(f"| {sname} | {r['unit']} | " + " | ".join(cells) + " |")
    with open(os.path.join(out, "bench.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))

    # 長條圖: 各場景極限 (以該場景最高等級正規化)
    fig, ax = plt.subplots(figsize=(11, 0.45 * len(res) + 1.5))
    yy = np.arange(len(res))
    hgt = 0.8 / len(names)
    colors = ["#888888", "#1f77e8", "#e8771f", "#2ca02c"]
    for j, n in enumerate(names):
        vals = []
        for sname, r in res.items():
            lv = r["levels"]
            mp = r["runs"][n]["max_pass"]
            idx = -1 if mp is None else lv.index(mp)
            vals.append((idx + 1) / len(lv))
        ax.barh(yy + j * hgt, vals, hgt, color=colors[j % 4], label=n)
        for y, (sname, r) in zip(yy, res.items()):
            mp = r["runs"][n]["max_pass"]
            ax.text(0.01 + vals[list(res).index(sname)], y + j * hgt, f"{mp if mp is not None else '—'} {r['unit']}",
                    va="center", fontsize=7)
    ax.set_yticks(yy + hgt * (len(names) - 1) / 2)
    ax.set_yticklabels(list(res))
    ax.invert_yaxis()
    ax.set_xlim(0, 1.18)
    ax.set_xlabel("撐住的等級 / 測試最高等級")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    ax.set_title("耐推 / 自平衡極限 (盲走, 同一組擾動逐級加大)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "bench.png"), dpi=110)

    if a.video and len(ctrls) == 2:
        make_video(env, res, names, ctrls, out)
    print("->", out)


def make_highlight(names, ctrls, clips, out):
    """精華 GIF: 指定幾個場景 / 等級, 兩個控制器左右並排 (給 README 用, 檔案小)"""
    env = be.BipedWheelEnv(seed=0, randomize=False, push=False, terrain=True, visual=True)
    ren = mujoco.Renderer(env.m, 360, 480)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = env.base_id
    cam.distance, cam.elevation, cam.azimuth = 2.8, -15, 125
    frames = []
    for c in clips:
        key, lv = c.split("=")
        sname, unit, levels, setup = next(x for x in SCEN if key in x[0])
        lv = float(lv)
        lv = int(lv) if lv.is_integer() else lv
        clip = []
        for n, ctrl in zip(names, ctrls):
            _, fr = run(env, ctrl, setup, to_si(unit, lv), render=ren, cam=cam, title=f"{sname}  {lv} {unit}")
            clip.append(fr)
        L = max(len(x) for x in clip)
        for x in clip:
            x += [x[-1]] * (L - len(x))
        for k in range(int(0.6 * 25), min(L, int(5.5 * 25))):       # 只取擾動前後 0.6–5.5 s (影格 25 fps)
            f1 = _label(clip[0][k], names[0], (90, 90, 90))
            f2 = _label(clip[1][k], names[1], (30, 110, 220))
            fr = np.hstack([f1, np.full((f1.shape[0], 4, 3), 255, np.uint8), f2])
            frames.append(cv2.resize(fr, (640, fr.shape[0] * 640 // fr.shape[1]), interpolation=cv2.INTER_AREA))
        print("  精華:", sname, lv, unit, flush=True)
    # 先寫暫存 mp4, 再用 ffmpeg 全域調色盤轉 GIF (比 PIL 逐格調色盤小很多)
    import shutil
    import subprocess
    tmp = os.path.join(out, "_highlight.mp4")
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), 25, (frames[0].shape[1], frames[0].shape[0]))
    for fr in frames:
        vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    vw.release()
    subprocess.run([shutil.which("ffmpeg"), "-y", "-loglevel", "error", "-i", tmp, "-vf",
                    "fps=8,scale=520:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=48[p];[b][p]paletteuse=dither=bayer:bayer_scale=5",
                    os.path.join(out, "highlight.gif")], check=True)
    os.remove(tmp)


def make_video(env, res, names, ctrls, out):
    """每個場景挑「兩者結果不同的最低等級」(沒有就挑兩者都過的最高等級), 左右並排串成一支影片"""
    ren = mujoco.Renderer(env.m, 480, 640)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = env.base_id
    cam.distance, cam.elevation, cam.azimuth = 2.8, -15, 125
    vw = None
    gif = []
    for sname, unit, levels, setup in SCEN:
        if sname not in res:
            continue
        oks = [res[sname]["runs"][n]["ok"] for n in names]
        diff = [i for i in range(len(levels)) if oks[0][i] != oks[1][i]]
        both = [i for i in range(len(levels)) if oks[0][i] and oks[1][i]]
        i = diff[0] if diff else (both[-1] if both else 0)
        lv = levels[i]
        clips = []
        for n, c in zip(names, ctrls):
            _, fr = run(env, c, setup, to_si(unit, lv), render=ren, cam=cam, title=f"{sname}  {lv} {unit}")
            clips.append(fr)
        L = max(len(c) for c in clips)
        for c in clips:
            while len(c) < L:
                c.append(c[-1])
        for k in range(L):
            f1 = _label(clips[0][k], names[0], (90, 90, 90))
            f2 = _label(clips[1][k], names[1], (30, 110, 220))
            fr = np.hstack([f1, np.full((f1.shape[0], 6, 3), 255, np.uint8), f2])
            if vw is None:
                vw = cv2.VideoWriter(os.path.join(out, "bench.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25,
                                     (fr.shape[1], fr.shape[0]))
            vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
            if k % 6 == 0:
                g = cv2.resize(fr, (560, fr.shape[0] * 560 // fr.shape[1]), interpolation=cv2.INTER_AREA)
                gif.append(Image.fromarray(g).convert("P", palette=Image.ADAPTIVE, colors=40))
        print("  影片:", sname, lv, unit, flush=True)
    vw.release()
    gif[0].save(os.path.join(out, "bench_small.gif"), save_all=True, append_images=gif[1:], duration=240, loop=0,
                optimize=True)
    # mp4v 很大 → 有 ffmpeg 就轉 H.264 (約 1/10)
    import shutil
    import subprocess
    ff = shutil.which("ffmpeg")
    if ff:
        src, dst = os.path.join(out, "bench.mp4"), os.path.join(out, "bench_h264.mp4")
        r = subprocess.run([ff, "-y", "-loglevel", "error", "-i", src, "-c:v", "libx264", "-crf", "28", "-preset", "slow",
                            "-pix_fmt", "yuv420p", dst])
        if r.returncode == 0:
            os.replace(dst, src)


if __name__ == "__main__":
    main()
