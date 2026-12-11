"""PPO 訓練 (stable-baselines3, CPU 多行程)。

    python train.py                       # 預設 30M 步, 16 個環境 / 4 個子行程
    python train.py --steps 5e6 --envs 8  # 快速試跑
    python train.py --name rl_dev --resume runs/rl_v1_walk/model_last.zip
    python train.py --name exp_hard --resume runs/_archive/exp_peak_penalty/model_last.zip --terrain --hard --a-wheel 24 --steps 6e6
    python train.py --name rl_v2_jump --task jump --resume runs/rl_v1_walk/model_last.zip --a-wheel 24 --steps 20e6
        (跳躍: 觀測 26 → 28 維, 從走路策略移植權重, 新輸入的權重補 0 → 一開始行為跟走路策略完全一樣)
    python train.py --name rl_v3_terrain --task terrain --hist 10 --priv --resume runs/rl_v2_jump/model_last.zip
        (架構升級, 見 proprio.py: actor 多看 9 幀歷史本體感測, critic 另外看 19 維特權資訊; 同樣補 0 移植)

    python train.py --name exp_jump_vimp --task jump --real --resume runs/exp_jump_20cm/model_last.zip \
        --vimp --lagrange --knee-spring 25 -40 0.3 ...
        (選配: --vimp 軟體避震 (動作 6 → 8, 觀測 +2, 補 0 移植行為不變)、--lagrange 過載懲罰自動調權重、
         --knee-spring 膝關節並聯扭簧 tau0 N·m / 零扭力角 / 每腿質量)

輸出 runs/<name>/: model_last.zip、vecnorm.pkl、checkpoints/、progress.csv (每輪 rollout 的獎勵分項、電流、跌倒率)
         model_best.zip + vecnorm_best.pkl + best.json (跳躍任務: 依訓練統計挑「不過載裡頂點誤差最小」的那一版)
         lagrange.json (--lagrange: 目前乘數, 續訓會接著用)
"""
import autoaway  # 開始正式訓練時自動判斷是否開「我不在電腦前」
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize

from vec_env import BatchedSubprocVecEnv

HERE = os.path.dirname(os.path.abspath(__file__))


def make_env(rank, seed, cfg):
    def _f():
        c = dict(cfg)
        hist, priv = c.pop("hist", 1), c.pop("priv", False)
        env = _base_env(rank, seed, c)
        if hist > 1 or priv:
            from proprio import ProprioWrapper
            env = ProprioWrapper(env, hist=hist, priv=priv)
        return env
    return _f


def _base_env(rank, seed, c):
    task = c.pop("task", "walk")
    if task == "terrain":
        from terrain_env import TerrainEnv
        return TerrainEnv(seed=seed + rank, terrain_seed=seed + rank, **c)
    if task == "jump":
        from jump_env import JumpEnv
        c.pop("terrain", None), c.pop("hard", None)
        return JumpEnv(seed=seed + rank, **c)
    c.pop("stairs", None)
    from biped_env import BipedWheelEnv
    return BipedWheelEnv(seed=seed + rank, **c)


def policy_spec(cfg, n_obs):
    """有特權資訊 → 非對稱 actor-critic (proprio.AsymPolicy); 否則一般 MlpPolicy"""
    if not cfg.get("priv"):
        return "MlpPolicy", {}
    from proprio import AsymPolicy, N_PRIV
    return AsymPolicy, dict(n_actor=n_obs - N_PRIV)


def transplant(src_path, venv, model_kw, seed, policy="MlpPolicy"):
    """觀測維度變大時 (走路 26 → 跳躍 28): 建新模型, 舊權重照抄, 第一層多出來的輸入欄補 0;
    觀測正規化也照抄 (新維度 mean 0 / var 1)。移植後策略行為與來源完全相同。"""
    import pickle
    old = PPO.load(src_path, device="cpu")
    model = PPO(policy, venv, **model_kw, seed=seed, device="cpu", verbose=0)
    sd_new = model.policy.state_dict()
    for k, v in old.policy.state_dict().items():
        if k not in sd_new:
            continue
        if sd_new[k].shape == v.shape:
            sd_new[k] = v.clone()
        else:
            # 觀測變多 → 第一層多出的輸入欄補 0; 動作變多 (vimp) → 輸出層多出的列補 0 (平均動作 0 = 標稱剛性)
            w = torch.zeros_like(sd_new[k])
            w[tuple(slice(0, n) for n in v.shape)] = v
            if k == "log_std":
                w[v.shape[0]:] = math.log(0.3)       # 新動作的探索標準差
            sd_new[k] = w
    model.policy.load_state_dict(sd_new)
    with open(os.path.join(os.path.dirname(os.path.abspath(src_path)), "vecnorm.pkl"), "rb") as f:
        vo = pickle.load(f)
    n = vo.obs_rms.mean.shape[0]
    venv.obs_rms.mean[:n], venv.obs_rms.var[:n] = vo.obs_rms.mean, vo.obs_rms.var
    venv.obs_rms.mean[n:], venv.obs_rms.var[n:] = 0.0, 1.0
    venv.obs_rms.count = vo.obs_rms.count
    venv.ret_rms = vo.ret_rms
    return model


# 觀測裡「上一個動作」的輪分量位置 (重力3 + 陀螺3 + 腿角4 + 腿速4 + 輪速2 = 16, 再 +2 / +5)
OBS_LAST_A_WHEEL = [18, 21]


def rescale_wheel(model, venv, k):
    """輪動作尺度從 A 改成 A/k 時, 把網路輸出 ×k、觀測中的上一個動作也 ×k → 策略行為完全不變"""
    an = model.policy.action_net
    with torch.no_grad():
        an.weight[[2, 5]] *= k
        an.bias[[2, 5]] *= k
        model.policy.log_std[[2, 5]] += math.log(k)
    venv.obs_rms.mean[OBS_LAST_A_WHEEL] *= k
    venv.obs_rms.var[OBS_LAST_A_WHEEL] *= k * k


class LogCB(BaseCallback):
    def __init__(self, out, save_every, warmup=0, append=False, lagrange=None):
        super().__init__()
        # 過載限制自動調權重: lagrange = 起始乘數 dict (None = 關閉)
        self.lag = dict(lagrange) if lagrange else None
        self.rate_ema = {}
        # 最佳模型: 平滑後的訓練統計 (EMA), 「不過載」的版本裡頂點誤差最小者
        self.ema, self.best, self.n_eval = {}, None, 0
        self.warmup, self.n_roll = warmup, 0
        self.out, self.save_every = out, save_every
        self.rows, self.ep, self.t0 = [], [], time.time()
        self.rsum = {}
        self.nstep = 0
        self.last_save = 0
        fn = os.path.join(out, "progress.csv")
        self.append = append and os.path.exists(fn) and os.path.getsize(fn) > 0
        self.f = open(fn, "a" if self.append else "w", newline="", encoding="utf-8")
        self.w = None

    def _on_step(self):
        for info in self.locals["infos"]:
            for k, v in info["rew"].items():
                self.rsum[k] = self.rsum.get(k, 0.0) + v
            self.nstep += 1
            if "episode_stats" in info:
                self.ep.append(info["episode_stats"])
        if self.num_timesteps - self.last_save >= self.save_every:
            self.last_save = self.num_timesteps
            self.model.save(os.path.join(self.out, "checkpoints", f"model_{self.num_timesteps // 1000}k"))
            self.training_env.save(os.path.join(self.out, "checkpoints", f"vecnorm_{self.num_timesteps // 1000}k.pkl"))   # 訓練過程影片用
            self.model.save(os.path.join(self.out, "model_last"))
            self.training_env.save(os.path.join(self.out, "vecnorm.pkl"))
        return True

    def _actor_params(self):
        p = self.model.policy
        return list(p.mlp_extractor.policy_net.parameters()) + list(p.action_net.parameters()) + [p.log_std]

    def _on_training_start(self):
        self.last_save = self.num_timesteps          # 續訓時從目前步數接著存
        if self.warmup:
            for q in self._actor_params():
                q.requires_grad_(False)

    def _on_rollout_end(self):
        self.n_roll += 1
        if self.warmup and self.n_roll == self.warmup:
            for q in self._actor_params():
                q.requires_grad_(True)
            print("價值網路暖機完成, 開始更新策略", flush=True)
        if not self.ep:
            return
        row = dict(steps=self.num_timesteps, minutes=round((time.time() - self.t0) / 60, 1),
                   ep_len=np.mean([e["steps"] for e in self.ep]),
                   fall_rate=np.mean([float(e["fell"]) for e in self.ep]),
                   i_leg_mean=np.mean([e["i_leg_mean"].mean() for e in self.ep]),
                   i_leg_peak=np.max([e["i_leg_peak"].max() for e in self.ep]))
        fe = [e for e in self.ep if "fn_peak" in e]
        if fe:
            row["wheel_fn_p95"] = float(np.percentile([e["fn_peak"] for e in fe], 95))
            row["wheel_over_rate"] = float(np.mean([e["fn_over"] > 0 for e in fe]))
        # 選用欄位: 不是每個回合都有 (例如地形回合走出邊界沒有 levels), 用「有的回合」算
        lvs = [e["levels"] for e in self.ep if "levels" in e]
        if lvs:
            row["terrain_level"] = float(np.mean(list(lvs[-1].values())))
            self.levels = lvs[-1]
        jp = [e for e in self.ep if "jumps" in e]
        if jp:
            je = [e["jump_err"] for e in jp if e["jumps"] and not np.isnan(e["jump_err"])]
            row["jumps_per_ep"] = np.mean([e["jumps"] for e in jp])
            row["jump_err_cm"] = 100 * np.mean(je) if je else float("nan")
        rp = [e for e in self.ep if "tau_leg_peak" in e]
        if rp:                                       # 實機模式: 回合內腿扭力 / 連桿力峰值的 p95
            row["tau_leg_p95"] = float(np.percentile([e["tau_leg_peak"] for e in rp], 95))
            row["coupler_p95"] = float(np.percentile([e["coupler_peak"] for e in rp], 95))
        co = [e for e in self.ep if "cpl_over" in e]
        if co:
            row["coupler_over_rate"] = float(np.mean([e["cpl_over"] for e in co]))
        if self.lag is not None:
            self._update_lagrange(row)
        for k, v in self.rsum.items():
            row["r_" + k] = v / max(1, self.nstep)
        self._check_best(row)
        if self.w is None:
            # 欄位以第一列為準; 之後才出現的選用欄位略過 (extrasaction), 缺的留空 → CSV 不會中途報錯
            opt = ["wheel_fn_p95", "wheel_over_rate", "terrain_level", "jumps_per_ep", "jump_err_cm",
                   "tau_leg_p95", "coupler_p95", "coupler_over_rate", "lam_wheel", "lam_coupler"]
            keys = list(row.keys())
            keys = keys[:6] + [k for k in opt if k not in keys[:6]] + [k for k in keys[6:] if k not in opt]
            self.w = csv.DictWriter(self.f, fieldnames=keys, extrasaction="ignore", restval="")
            if not self.append:
                self.w.writeheader()
        self.w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
        self.f.flush()
        print(f"[{row['minutes']:6.1f} min] {row['steps']/1e6:6.2f}M  ep_len {row['ep_len']:6.1f}  fall {row['fall_rate']:.2f}  "
              f"vx {row.get('r_track_vx', 0):.2f}/2  wz {row.get('r_track_wz', 0):.2f}/1  "
              f"I_leg 平均 {row['i_leg_mean']:.2f} A 峰值 {row['i_leg_peak']:.1f} A"
              + (f"  跳 {row['jumps_per_ep']:.1f}/回合 誤差 {row['jump_err_cm']:.1f} cm 頂點獎 {row.get('r_jump_apex', 0):.3f}"
                 if "jumps_per_ep" in row else "")
              + (f"  輪力 p95 {row['wheel_fn_p95']:.0f} N 過載 {row['wheel_over_rate']:.2f}" if "wheel_fn_p95" in row else "")
              + (f"  腿扭力 p95 {row['tau_leg_p95']:.0f} N·m 連桿 p95 {row['coupler_p95']:.0f} N" if "tau_leg_p95" in row else "")
              + (f"  地形等級 平均 {row['terrain_level']:.2f}" if "terrain_level" in row else "")
              + (f"  乘數 輪 {row['lam_wheel']:.2f} 連桿 {row['lam_coupler']:.2f}" if "lam_wheel" in row else ""), flush=True)
        self.ep, self.rsum, self.nstep = [], {}, 0

    # ---------------------------------------------------------------- 過載限制自動調權重
    LAG_ETA, LAG_EMA = 0.04, 0.3

    def _update_lagrange(self, row):
        """過載比例 (EMA 平滑) 高於目標 → 乘數 ×exp(+), 低於 → 慢慢放鬆; 推給所有環境並存 lagrange.json"""
        import hw
        rates = dict(wheel=row.get("wheel_over_rate"), coupler=row.get("coupler_over_rate"))
        for k, r in rates.items():
            if r is None or k not in self.lag:
                continue
            e = self.rate_ema.get(k, r)
            e += self.LAG_EMA * (r - e)
            self.rate_ema[k] = e
            tgt = hw.LAG_TARGET[k]
            step = float(np.clip(self.LAG_ETA * (e - tgt) / tgt, -0.05, 0.15))   # 每輪最多 ×1.16 / ÷1.05 (回合少時比例很吵)
            self.lag[k] = float(np.clip(self.lag[k] * math.exp(step), *hw.LAG_RANGE))
        self.training_env.env_method("set_lagrange", self.lag)
        row["lam_wheel"], row["lam_coupler"] = self.lag.get("wheel", 1.0), self.lag.get("coupler", 1.0)
        with open(os.path.join(self.out, "lagrange.json"), "w", encoding="utf-8") as f:
            json.dump(dict(lag=self.lag, rate_ema=self.rate_ema, steps=self.num_timesteps), f, indent=1)

    def _on_training_end(self):
        if self.lag is not None:
            self.training_env.env_method("set_lagrange", self.lag)

    # ---------------------------------------------------------------- 最佳模型
    BEST_MIN_ROLL = 10            # 前幾輪不選 (EMA 還沒穩、暖機中)

    def _check_best(self, row):
        """跳躍任務: 跌倒 ≤ 2 %、輪力 / 連桿過載比例 ≤ 目標 (hw.LAG_TARGET) 的版本裡, 平滑後頂點誤差最小者存成 model_best。
        都還不合格時, 存「過載超標最少」的版本 (feasible = False)。"""
        if "jump_err_cm" not in row or not np.isfinite(row["jump_err_cm"]) or row.get("jumps_per_ep", 0) < 1:
            return
        import hw
        for k in ("fall_rate", "jump_err_cm", "wheel_over_rate", "coupler_over_rate"):
            if k in row and np.isfinite(row[k]):
                self.ema[k] = row[k] if k not in self.ema else self.ema[k] + 0.3 * (row[k] - self.ema[k])
        self.n_eval += 1
        if self.n_eval < self.BEST_MIN_ROLL:
            return
        ex = max(0.0, self.ema["fall_rate"] - 0.02) * 5 \
            + max(0.0, self.ema.get("wheel_over_rate", 0.0) - hw.LAG_TARGET["wheel"]) \
            + max(0.0, self.ema.get("coupler_over_rate", 0.0) - hw.LAG_TARGET["coupler"])
        key = (ex <= 0.0, -ex, -self.ema["jump_err_cm"])
        if self.best is None or key > self.best:
            self.best = key
            self.model.save(os.path.join(self.out, "model_best"))
            self.training_env.save(os.path.join(self.out, "vecnorm_best.pkl"))
            with open(os.path.join(self.out, "best.json"), "w", encoding="utf-8") as f:
                json.dump(dict(steps=self.num_timesteps, feasible=bool(ex <= 0.0), excess=round(ex, 4),
                               ema={k: round(v, 4) for k, v in self.ema.items()}), f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=float, default=30e6)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="rl_dev")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--init", default=None, help="從 BC 預訓練模型開始微調 (bc_pretrain.py 的 model_bc.zip)")
    ap.add_argument("--warmup", type=int, default=None,
                    help="前 N 輪只訓練價值網路 (策略凍結); 預設 --init 15 輪、--resume 0 輪")
    ap.add_argument("--terrain", action="store_true", help="隨機障礙物 (凸塊 / 台階 / 斜坡)")
    ap.add_argument("--hard", action="store_true", help="強化隨機化: 大推擾、落下、負重、延遲、IMU 偏移")
    ap.add_argument("--a-wheel", type=float, default=None, help="輪動作尺度 rad/s (預設沿用來源模型)")
    ap.add_argument("--task", default="walk", choices=["walk", "jump", "terrain"])
    ap.add_argument("--dock", type=float, default=0.0, help="地形任務: 從站架起步的回合比例")
    ap.add_argument("--jump-rate", type=float, default=0.3, help="地形任務: 隨機跳躍指令頻率 (1 = 每 2–4 s 一次)")
    ap.add_argument("--rows", default=None, help="地形任務: 只用這些地形 (逗號分隔, terrain.ROWS)")
    ap.add_argument("--stairs", type=float, default=0.0, help="跳躍任務: 擺台階的回合比例")
    ap.add_argument("--tq-cap", type=float, default=None, help="跳躍任務: 腿扭力硬上限 N·m (= 實機驅動器扭力限制)")
    ap.add_argument("--h-range", type=float, nargs=2, default=None, help="跳躍任務: 跳躍目標範圍 m, 例如 0.03 0.10")
    ap.add_argument("--no-videos", action="store_true", help="不要自動錄訓練過程影片 (progress_video.py)")
    ap.add_argument("--real", action="store_true",
                    help="實機可實現限制: 原地跳 3–6 cm、腿扭力軟上限 60 N·m、連桿力 (6800)、蹲深、落地輪力 (jump_env REAL_*)")
    ap.add_argument("--cpl-soft", type=float, default=None, help="跳躍 / 地形: 連桿力軟上限 N (直接指定, 優先於 --bearing)")
    ap.add_argument("--bearing", default=None, help="跳躍 / 地形: 連桿孔軸承 (hw.BEARINGS 的鍵, 例 GE10C) → 軟上限取其注意線")
    ap.add_argument("--hist", type=int, default=None, help="actor 觀測加上過去 K−1 幀本體感測 (proprio.py; 預設沿用來源模型)")
    ap.add_argument("--priv", action="store_true", default=None, help="critic 另外看特權資訊 (非對稱 actor-critic)")
    ap.add_argument("--leg-std", type=float, default=None, help="移植時把腿動作的探索標準差至少拉到這個值 (例如 0.3)")
    ap.add_argument("--vimp", action="store_true", default=None, help="軟體避震: 策略多輸出左 / 右腿剛性倍率 (動作 6 → 8)")
    ap.add_argument("--lagrange", action="store_true", default=None, help="輪力 / 連桿過載懲罰自動調權重 (目標 hw.LAG_TARGET)")
    ap.add_argument("--knee-spring", type=float, nargs="+", default=None,
                    help="膝關節並聯扭簧: tau0 N·m (標稱站姿) ref 度 (零扭力角) [每腿質量 kg], 例: 25 -40 0.3")
    a = ap.parse_args()
    autoaway.on_train_start(f"train.py --name {a.name}", steps=a.steps)   # 正式訓練 → 自動開「我不在電腦前」
    out = os.path.join(HERE, "runs", a.name)
    os.makedirs(os.path.join(out, "checkpoints"), exist_ok=True)
    torch.set_num_threads(2)

    from biped_env import A_WHEEL, load_cfg
    src = a.resume or a.init
    a_wheel_old = load_cfg(os.path.dirname(os.path.abspath(src))).get("a_wheel", A_WHEEL) if src else A_WHEEL
    a_wheel = a.a_wheel or a_wheel_old
    cfg = dict(terrain=a.terrain, hard=a.hard, a_wheel=a_wheel)
    if a.task == "jump":
        cfg = dict(task="jump", stairs=a.stairs, a_wheel=a_wheel)
        if a.real:
            cfg["real"] = True
        if a.tq_cap:
            cfg["tq_cap"] = a.tq_cap
        if a.h_range:
            cfg["h_range"] = list(a.h_range)
        if a.cpl_soft:
            cfg["cpl_soft"] = a.cpl_soft
        if a.bearing:
            cfg["link_bearing"] = a.bearing
    elif a.task == "terrain":
        cfg = dict(task="terrain", p_dock=a.dock, jump_rate=a.jump_rate, a_wheel=a_wheel,
                   rows=a.rows.split(",") if a.rows else None)
        for k, v in (("real", a.real or None), ("tq_cap", a.tq_cap), ("cpl_soft", a.cpl_soft), ("link_bearing", a.bearing)):
            if v:
                cfg[k] = v
    src_cfg = load_cfg(os.path.dirname(os.path.abspath(src))) if src else {}
    # 選配沿用來源模型 (vimp 改變動作維度, 一定要跟來源一致或明確開啟); lagrange / 彈簧也沿用
    for k, v in (("vimp", a.vimp), ("lagrange", a.lagrange), ("knee_spring", a.knee_spring)):
        v = v if v is not None else src_cfg.get(k)
        if v and cfg.get("task") in ("jump", "terrain"):
            cfg[k] = v
    hist = a.hist if a.hist is not None else src_cfg.get("hist", 1)
    priv = a.priv if a.priv is not None else src_cfg.get("priv", False)
    if hist > 1 or priv:
        cfg.update(hist=hist, priv=bool(priv))
    ovr = os.path.join(out, "cfg_override.json")      # 事先放好的覆寫 (例: 串接中途改軸承規格)
    if os.path.exists(ovr):
        with open(ovr, encoding="utf-8") as f:
            o = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
        cfg.update(o)
        print("套用 cfg_override.json", o, flush=True)
    with open(os.path.join(out, "env_cfg.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    print("環境設定", cfg, flush=True)
    if a.task == "jump" and a.steps >= 1e6 and not a.no_videos:
        # 訓練過程影片: 背景程式每個 checkpoint 錄一段原地跳 → runs/<name>/videos/ (progress_video.py)
        src_m = [f"--extra=起點={os.path.abspath(src)}"] if src else []
        subprocess.Popen([sys.executable, os.path.join(HERE, "progress_video.py"), "--run", out, "--watch"] + src_m,
                         stdout=open(os.path.join(out, "videos.log"), "a", encoding="utf-8"), stderr=subprocess.STDOUT,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        print("訓練過程影片 →", os.path.join(out, "videos"), flush=True)

    venv = BatchedSubprocVecEnv([make_env(i, a.seed * 1000, cfg) for i in range(a.envs)], a.workers)
    venv = VecMonitor(venv)
    vn_path = os.path.join(out, "vecnorm.pkl")
    src_vn = os.path.join(os.path.dirname(os.path.abspath(src)), "vecnorm.pkl") if src else None
    n_obs = venv.observation_space.shape[0]
    pol, pol_kw = policy_spec(cfg, n_obs)
    _src_m = PPO.load(src, device="cpu") if src else None
    n_src = _src_m.observation_space.shape[0] if src else n_obs
    if src and _src_m.action_space.shape != venv.action_space.shape and n_src == n_obs:
        raise SystemExit("動作維度跟來源模型不同但觀測相同, 無法移植 (檢查 --vimp)")
    del _src_m
    if src and n_src == n_obs and os.path.exists(src_vn) and not os.path.exists(vn_path):
        import shutil
        shutil.copy(src_vn, vn_path)                 # 續訓: 沿用來源的觀測正規化
    if src and n_src != n_obs:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)   # transplant() 會填入
    elif src and os.path.exists(vn_path):
        venv = VecNormalize.load(vn_path, venv)
        venv.training, venv.norm_reward = True, True
        if a.init:
            # 凍結觀測正規化: BC 網路是用這組 mean/var 訓練的, 若繼續更新,
            # 同一個網路看到的輸入會漂移, 策略即使凍結也會退化 (實測暖機期跌倒率 0.07 → 1.0)
            venv.obs_rms.count = 1e12
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)

    if a.resume and n_src != n_obs:
        model = transplant(a.resume, venv, dict(
            n_steps=512, batch_size=2048, n_epochs=5, learning_rate=2e-4, gamma=0.99, gae_lambda=0.95,
            clip_range=0.2, ent_coef=0.001, vf_coef=0.5, max_grad_norm=1.0, target_kl=0.03,
            policy_kwargs=dict(net_arch=dict(pi=[256, 128, 64], vf=[256, 128, 64]), activation_fn=torch.nn.ELU,
                               **pol_kw)),
            a.seed, policy=pol)
        print(f"觀測 {n_src} → {n_obs} 維, 已移植權重 (新輸入補 0)", flush=True)
        if a_wheel != a_wheel_old:
            rescale_wheel(model, venv, a_wheel_old / a_wheel)
            print(f"輪動作尺度 {a_wheel_old} → {a_wheel} rad/s, 已換算網路輸出與觀測正規化", flush=True)
        if a.leg_std:
            with torch.no_grad():
                ls = model.policy.log_std
                for i in (0, 1, 3, 4):
                    ls[i] = max(float(ls[i]), math.log(a.leg_std))
            print("腿探索 std", np.exp(model.policy.log_std.detach().numpy()).round(3), flush=True)
    elif a.resume:
        model = PPO.load(a.resume, env=venv, device="cpu")
        if a.leg_std:                                # 續訓也能拉高腿的探索 (新限制下要重新找動作)
            with torch.no_grad():
                ls = model.policy.log_std
                for i in (0, 1, 3, 4):
                    ls[i] = max(float(ls[i]), math.log(a.leg_std))
            print("腿探索 std", np.exp(model.policy.log_std.detach().numpy()).round(3), flush=True)
        if a_wheel != a_wheel_old:
            rescale_wheel(model, venv, a_wheel_old / a_wheel)
            print(f"輪動作尺度 {a_wheel_old} → {a_wheel} rad/s, 已換算網路輸出與觀測正規化", flush=True)
    elif a.init:
        # BC 初始化: 小學習率 + 小 clip, 先凍結策略只練價值網路, 避免一開始就把會平衡的策略洗掉
        model = PPO(pol, venv, n_steps=512, batch_size=2048, n_epochs=5, learning_rate=1e-4,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.1, ent_coef=0.0, vf_coef=0.5, max_grad_norm=1.0,
                    target_kl=0.02,
                    policy_kwargs=dict(net_arch=dict(pi=[256, 128, 64], vf=[256, 128, 64]),
                                       activation_fn=torch.nn.ELU, log_std_init=-2.0, **pol_kw),
                    seed=a.seed, device="cpu", verbose=0)
        bc = PPO.load(a.init, device="cpu")
        model.policy.load_state_dict(bc.policy.state_dict())
    else:
        model = PPO(pol, venv, n_steps=512, batch_size=2048, n_epochs=5, learning_rate=3e-4,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.003, vf_coef=0.5, max_grad_norm=1.0,
                    target_kl=0.03,
                    policy_kwargs=dict(net_arch=dict(pi=[256, 128, 64], vf=[256, 128, 64]),
                                       activation_fn=torch.nn.ELU, log_std_init=-1.0, **pol_kw),
                    seed=a.seed, device="cpu", verbose=0)
    fresh = a.resume is None or n_src != n_obs
    lag0 = None
    if cfg.get("lagrange"):
        lag0 = dict(wheel=1.0, coupler=1.0)
        for d_ in (out, os.path.dirname(os.path.abspath(src)) if src else None):     # 續訓 / 接續來源的乘數
            p_ = os.path.join(d_, "lagrange.json") if d_ else None
            if p_ and os.path.exists(p_):
                lag0.update(json.load(open(p_, encoding="utf-8"))["lag"])
                print("過載乘數接續", p_, lag0, flush=True)
                break
        venv.env_method("set_lagrange", lag0)
    cb = LogCB(out, save_every=1_000_000, warmup=a.warmup if a.warmup is not None else (15 if a.init or n_src != n_obs else 0),
               append=not fresh, lagrange=lag0)
    model.learn(total_timesteps=int(a.steps), callback=cb, reset_num_timesteps=fresh)
    model.save(os.path.join(out, "model_last"))
    venv.save(vn_path)
    print("done ->", out)


if __name__ == "__main__":
    main()
