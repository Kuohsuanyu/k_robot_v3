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
    def __init__(self, out, save_every, warmup=0, append=False):
        super().__init__()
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
        for k, v in self.rsum.items():
            row["r_" + k] = v / max(1, self.nstep)
        if self.w is None:
            self.w = csv.DictWriter(self.f, fieldnames=list(row.keys()))
            if not self.append:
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
    ap.add_argument("--init", default=None, help="從 BC 預訓練模型開始微調 (bc_pretrain.py 的 model_bc.zip)")
    ap.add_argument("--warmup", type=int, default=15, help="微調前 N 輪只訓練價值網路 (策略凍結)")
    a = ap.parse_args()
    out = os.path.join(HERE, "runs", a.name)
    os.makedirs(os.path.join(out, "checkpoints"), exist_ok=True)
    torch.set_num_threads(2)

    venv = BatchedSubprocVecEnv([make_env(i, a.seed * 1000) for i in range(a.envs)], a.workers)
    venv = VecMonitor(venv)
    vn_path = os.path.join(out, "vecnorm.pkl")
    if (a.resume or a.init) and os.path.exists(vn_path):
        venv = VecNormalize.load(vn_path, venv)
        venv.training, venv.norm_reward = True, True
        if a.init:
            # 凍結觀測正規化: BC 網路是用這組 mean/var 訓練的, 若繼續更新,
            # 同一個網路看到的輸入會漂移, 策略即使凍結也會退化 (實測暖機期跌倒率 0.07 → 1.0)
            venv.obs_rms.count = 1e12
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)

    if a.resume:
        model = PPO.load(a.resume, env=venv, device="cpu")
    elif a.init:
        # BC 初始化: 小學習率 + 小 clip, 先凍結策略只練價值網路, 避免一開始就把會平衡的策略洗掉
        model = PPO("MlpPolicy", venv, n_steps=512, batch_size=2048, n_epochs=5, learning_rate=1e-4,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.1, ent_coef=0.0, vf_coef=0.5, max_grad_norm=1.0,
                    target_kl=0.02,
                    policy_kwargs=dict(net_arch=dict(pi=[256, 128, 64], vf=[256, 128, 64]),
                                       activation_fn=torch.nn.ELU, log_std_init=-2.0),
                    seed=a.seed, device="cpu", verbose=0)
        bc = PPO.load(a.init, device="cpu")
        model.policy.load_state_dict(bc.policy.state_dict())
    else:
        model = PPO("MlpPolicy", venv, n_steps=512, batch_size=2048, n_epochs=5, learning_rate=3e-4,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.003, vf_coef=0.5, max_grad_norm=1.0,
                    target_kl=0.03,
                    policy_kwargs=dict(net_arch=dict(pi=[256, 128, 64], vf=[256, 128, 64]),
                                       activation_fn=torch.nn.ELU, log_std_init=-1.0),
                    seed=a.seed, device="cpu", verbose=0)
    cb = LogCB(out, save_every=1_000_000, warmup=a.warmup if a.init else 0, append=a.resume is not None)
    model.learn(total_timesteps=int(a.steps), callback=cb, reset_num_timesteps=a.resume is None)
    model.save(os.path.join(out, "model_last"))
    venv.save(vn_path)
    print("done ->", out)


if __name__ == "__main__":
    main()
