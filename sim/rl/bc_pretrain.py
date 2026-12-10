"""行為複製 (BC) + DAgger: 用 LQR 示範控制器初始化 PPO 策略網路, 之後再用 PPO 微調。

為什麼: 輪式倒單擺一開始就會倒 (< 1 s), PPO 從零學平衡在 CPU 上要上億步。
先讓網路模仿 LQR (只用實機拿得到的觀測), 得到一個「會平衡、會照指令走」的純神經網路策略,
PPO 再從這裡開始改善追蹤、能耗、抗擾, 並學會用腿。

    python bc_pretrain.py --name rl_v1_walk  → runs/rl_v1_walk/model_bc.zip + vecnorm.pkl
    python train.py --name rl_v1_walk --init runs/rl_v1_walk/model_bc.zip --steps 6e6
"""
import argparse
import os

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import biped_env as be
from expert import LQRExpert

HERE = os.path.dirname(os.path.abspath(__file__))
NET = dict(net_arch=dict(pi=[256, 128, 64], vf=[256, 128, 64]), activation_fn=torch.nn.ELU, log_std_init=-2.0)


def rollout(env, ex, model, rms, n_steps, beta, rng):
    """執行混合策略 (機率 beta 用專家動作, 否則用網路), 全部以專家動作標註"""
    O, A = [], []
    o, _ = env.reset()
    ex.reset()
    falls = eps = 0
    for _ in range(n_steps):
        a_exp = ex.act()
        O.append(o)
        A.append(a_exp)
        if model is None or rng.random() < beta:
            a = a_exp
        else:
            on = np.clip((o - rms[0]) / np.sqrt(rms[1] + 1e-8), -10, 10)
            a, _ = model.predict(on, deterministic=True)
            a = a + rng.normal(0, 0.05, 6)
        o, r, te, tr, info = env.step(a)
        if te or tr:
            falls += int(te)
            eps += 1
            o, _ = env.reset()
            ex.reset()
    return np.array(O), np.array(A), falls, eps


def fit(model, O, A, rms, epochs=30, lr=1e-3):
    pol = model.policy
    opt = torch.optim.Adam(list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters()), lr=lr)
    X = torch.tensor(np.clip((O - rms[0]) / np.sqrt(rms[1] + 1e-8), -10, 10), dtype=torch.float32)
    Y = torch.tensor(A, dtype=torch.float32)
    n = len(X)
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, 1024):
            idx = perm[i:i + 1024]
            feat = pol.extract_features(X[idx], pol.pi_features_extractor)
            mu = pol.action_net(pol.mlp_extractor.forward_actor(feat))
            loss = ((mu - Y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="rl_v1_walk")
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--steps", type=int, default=40000)
    a = ap.parse_args()
    out = os.path.join(HERE, "runs", a.name)
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0)
    env = be.BipedWheelEnv(seed=11, randomize=True)
    ex = LQRExpert(env)
    venv = VecNormalize(DummyVecEnv([lambda: be.BipedWheelEnv(seed=0)]), norm_obs=True, norm_reward=True,
                        clip_obs=10.0, gamma=0.99)
    model = PPO("MlpPolicy", venv, policy_kwargs=NET, device="cpu", seed=0)

    O_all, A_all = [], []
    rms = None
    use = None
    for it in range(a.iters):
        beta = 1.0 if it == 0 else max(0.0, 0.5 - 0.15 * it)
        O, A, falls, eps = rollout(env, ex, use, rms if rms is not None else (0, 1), a.steps, beta, rng)
        O_all.append(O)
        A_all.append(A)
        Oc, Ac = np.concatenate(O_all), np.concatenate(A_all)
        if it == 0:
            rms = (Oc.mean(0), Oc.var(0) + 1e-4)
        loss = fit(model, Oc, Ac, rms, epochs=30 if it == 0 else 15)
        use = model
        print(f"DAgger {it}: beta {beta:.2f}  資料 {len(Oc)}  跌倒 {falls}/{max(eps, 1)}  BC loss {loss:.5f}", flush=True)

    # 純網路策略測試 (不用專家)
    O, A, falls, eps = rollout(env, ex, model, rms, 20000, 0.0, rng)
    print(f"BC 策略單獨執行 20000 步: 跌倒 {falls} / {eps} 回合", flush=True)

    venv.obs_rms.mean = rms[0].astype(np.float64)
    venv.obs_rms.var = rms[1].astype(np.float64)
    venv.obs_rms.count = float(len(np.concatenate(O_all)))
    venv.save(os.path.join(out, "vecnorm.pkl"))
    model.save(os.path.join(out, "model_bc"))
    print("->", out)


if __name__ == "__main__":
    main()
