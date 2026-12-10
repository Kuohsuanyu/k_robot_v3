"""PPO 訓練 (stable-baselines3, CPU 多行程)。

    python train.py                       # 預設 30M 步, 16 個環境 / 4 個子行程
    python train.py --steps 5e6 --envs 8  # 快速試跑
    python train.py --resume runs/ppo_v1/model_last.zip

輸出 runs/<name>/: model_last.zip、vecnorm.pkl、checkpoints/、progress.csv (每輪 rollout 的獎勵分項、電流、跌倒率)
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize

from vec_env import BatchedSubprocVecEnv

HERE = os.path.dirname(os.path.abspath(__file__))


def make_env(rank, seed):
    def _f():
        from biped_env import BipedWheelEnv
        return BipedWheelEnv(seed=seed + rank)
    return _f


class LogCB(BaseCallback):
    def __init__(self, out, save_every):
        super().__init__()
        self.out, self.save_every = out, save_every
        self.rows, self.ep, self.t0 = [], [], time.time()
        self.rsum = {}
        self.nstep = 0
        self.last_save = 0
        self.f = open(os.path.join(out, "progress.csv"), "w", newline="", encoding="utf-8")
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
            self.model.save(os.path.join(self.out, "model_last"))
            self.training_env.save(os.path.join(self.out, "vecnorm.pkl"))
        return True

    def _on_rollout_end(self):
        if not self.ep:
            return
        row = dict(steps=self.num_timesteps, minutes=round((time.time() - self.t0) / 60, 1),
                   ep_len=np.mean([e["steps"] for e in self.ep]),
                   fall_rate=np.mean([float(e["fell"]) for e in self.ep]),
                   i_leg_mean=np.mean([e["i_leg_mean"].mean() for e in self.ep]),
                   i_leg_peak=np.max([e["i_leg_peak"].max() for e in self.ep]))
        for k, v in self.rsum.items():
            row["r_" + k] = v / max(1, self.nstep)
        if self.w is None:
            self.w = csv.DictWriter(self.f, fieldnames=list(row.keys()))
            self.w.writeheader()
        self.w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
        self.f.flush()
        print(f"[{row['minutes']:6.1f} min] {row['steps']/1e6:6.2f}M  ep_len {row['ep_len']:6.1f}  fall {row['fall_rate']:.2f}  "
              f"vx {row.get('r_track_vx', 0):.2f}/2  wz {row.get('r_track_wz', 0):.2f}/1  "
              f"I_leg 平均 {row['i_leg_mean']:.2f} A 峰值 {row['i_leg_peak']:.1f} A", flush=True)
        self.ep, self.rsum, self.nstep = [], {}, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=float, default=30e6)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="ppo_v1")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    out = os.path.join(HERE, "runs", a.name)
    os.makedirs(os.path.join(out, "checkpoints"), exist_ok=True)
    torch.set_num_threads(2)

    venv = BatchedSubprocVecEnv([make_env(i, a.seed * 1000) for i in range(a.envs)], a.workers)
    venv = VecMonitor(venv)
    vn_path = os.path.join(out, "vecnorm.pkl")
    if a.resume and os.path.exists(vn_path):
        venv = VecNormalize.load(vn_path, venv)
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)

    if a.resume:
        model = PPO.load(a.resume, env=venv, device="cpu")
    else:
        model = PPO("MlpPolicy", venv, n_steps=512, batch_size=2048, n_epochs=5, learning_rate=3e-4,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.003, vf_coef=0.5, max_grad_norm=1.0,
                    target_kl=0.03,
                    policy_kwargs=dict(net_arch=dict(pi=[256, 128, 64], vf=[256, 128, 64]),
                                       activation_fn=torch.nn.ELU, log_std_init=-1.0),
                    seed=a.seed, device="cpu", verbose=0)
    cb = LogCB(out, save_every=1_000_000)
    model.learn(total_timesteps=int(a.steps), callback=cb, reset_num_timesteps=a.resume is None)
    model.save(os.path.join(out, "model_last"))
    venv.save(vn_path)
    print("done ->", out)


if __name__ == "__main__":
    main()
