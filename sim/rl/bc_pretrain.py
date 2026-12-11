"""行為複製 (BC) + DAgger: 用示範控制器初始化 PPO 策略網路, 之後再用 PPO 微調。

  --task walk (預設): LQR 示範 → rl_v1_walk
  --task jump       : jump_expert (rl_v1_walk + 蹲 / 閉環蹬 / 收腿) 示範 → rl_v2_jump
                      學生網路從 rl_v1_walk 權重暖啟動 (觀測 26 → 28 維, 新輸入補 0; 輪尺度 12 → 24 rad/s 換算)

為什麼: 輪式倒單擺一開始就會倒 (< 1 s), PPO 從零學平衡在 CPU 上要上億步。
先讓網路模仿 LQR (只用實機拿得到的觀測), 得到一個「會平衡、會照指令走」的純神經網路策略,
PPO 再從這裡開始改善追蹤、能耗、抗擾, 並學會用腿。

    python bc_pretrain.py --name rl_v1_walk  → runs/rl_v1_walk/model_bc.zip + vecnorm.pkl
    python train.py --name rl_v1_walk --init runs/rl_v1_walk/model_bc.zip --steps 6e6

    python bc_pretrain.py --task jump --name rl_v2_jump --stairs 0.2
    python train.py --task jump --name rl_v2_jump --init runs/rl_v2_jump/model_bc.zip --stairs 0.3 --steps 2e7
"""
import autoaway  # 開始正式訓練時自動判斷是否開「我不在電腦前」
import json
import pickle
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
        a_exp = ex.act(o)
        O.append(o)
        A.append(a_exp)
        if model is None or rng.random() < beta:
            a = a_exp
        else:
            on = np.clip((o - rms[0]) / np.sqrt(rms[1] + 1e-8), -10, 10)
            a, _ = model.predict(on, deterministic=True)
            a = np.clip(a + rng.normal(0, 0.05, 6), -1, 1)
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


def warm_start(model, src, n_obs, k_wheel):
    """從走路策略複製權重 (輸入層多的欄位補 0) + 觀測正規化; 輪動作尺度換算 k_wheel = A_old / A_new"""
    old = PPO.load(src, device="cpu")
    sd, new = old.policy.state_dict(), model.policy.state_dict()
    for k, v in sd.items():
        if k in new and new[k].shape != v.shape:
            w = torch.zeros_like(new[k])
            w[:, :v.shape[1]] = v
            sd[k] = w
    model.policy.load_state_dict(sd)
    with torch.no_grad():
        an = model.policy.action_net
        an.weight[[2, 5]] *= k_wheel
        an.bias[[2, 5]] *= k_wheel
    with open(os.path.join(os.path.dirname(src), "vecnorm.pkl"), "rb") as f:
        v = pickle.load(f)
    n0 = v.obs_rms.mean.shape[0]
    mean, var = np.zeros(n_obs), np.ones(n_obs)
    mean[:n0], var[:n0] = v.obs_rms.mean, v.obs_rms.var
    for i in (18, 21):                                  # 觀測中上一步的輪動作
        mean[i] *= k_wheel
        var[i] *= k_wheel ** 2
    return mean, var, n0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["walk", "jump"], default="walk")
    ap.add_argument("--name", default=None)
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--stairs", type=float, default=0.2, help="jump: 擺台階的回合比例")
    ap.add_argument("--real", action="store_true", help="jump: 實機版 (原地、扭力上限、實機版示範 jump_expert.REAL_KW)")
    ap.add_argument("--tq-cap", type=float, default=None, help="jump: 腿扭力硬上限 N·m (= 實機驅動器扭力限制)")
    ap.add_argument("--h-range", type=float, nargs=2, default=None, help="jump: 跳躍目標範圍 m, 例如 0.02 0.04")
    a = ap.parse_args()
    a.name = a.name or ("rl_v1_walk" if a.task == "walk" else "rl_v2_jump")
    autoaway.on_train_start(f"bc_pretrain.py --name {a.name}", steps=None if a.iters >= 3 else 0)
    out = os.path.join(HERE, "runs", a.name)
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0)
    rms = None
    if a.task == "walk":
        env = be.BipedWheelEnv(seed=11, randomize=True)
        ex = LQRExpert(env)
        venv = VecNormalize(DummyVecEnv([lambda: be.BipedWheelEnv(seed=0)]), norm_obs=True, norm_reward=True,
                            clip_obs=10.0, gamma=0.99)
        model = PPO("MlpPolicy", venv, policy_kwargs=NET, device="cpu", seed=0)
    else:
        import jump_env as je
        from jump_expert import JumpExpert, WALK, REAL_KW
        jkw = dict(stairs=a.stairs)
        if a.real:
            jkw = dict(stairs=0.0, real=True, tq_cap=a.tq_cap, h_range=a.h_range)
        env = je.JumpEnv(seed=11, **jkw)
        ex = JumpExpert(env, **(REAL_KW if a.real else {}))
        venv = VecNormalize(DummyVecEnv([lambda: je.JumpEnv(seed=0, **jkw)]), norm_obs=True, norm_reward=True,
                            clip_obs=10.0, gamma=0.99)
        model = PPO("MlpPolicy", venv, policy_kwargs=NET, device="cpu", seed=0)
        mean, var, n0 = warm_start(model, WALK, env.observation_space.shape[0], ex.k_wheel)
        rms = (mean, var)
        with open(os.path.join(out, "env_cfg.json"), "w", encoding="utf-8") as f:
            cfg = dict(task="jump", stairs=jkw["stairs"], a_wheel=env.a_wheel)
            if a.real:
                cfg.update(real=True, tq_cap=a.tq_cap, h_range=a.h_range)
            json.dump(cfg, f, indent=1)
        print(f"暖啟動: {WALK} (觀測 {n0} → {len(mean)} 維, 輪尺度 ×{ex.k_wheel})", flush=True)

    O_all, A_all = [], []
    use = model if rms is not None else None
    warm = rms is not None
    for it in range(a.iters):
        beta = (1.0 if it == 0 else max(0.0, 0.5 - 0.15 * it)) if not warm else max(0.0, 0.7 - 0.15 * it)
        O, A, falls, eps = rollout(env, ex, use, rms if rms is not None else (0, 1), a.steps, beta, rng)
        O_all.append(O)
        A_all.append(A)
        Oc, Ac = np.concatenate(O_all), np.concatenate(A_all)
        if it == 0 and not warm:
            rms = (Oc.mean(0), Oc.var(0) + 1e-4)
        elif it == 0:
            n0 = 26                                       # 暖啟動: 前 26 維沿用走路的正規化, 新的跳躍指令欄位用資料統計
            rms[0][n0:], rms[1][n0:] = Oc[:, n0:].mean(0), Oc[:, n0:].var(0) + 1e-4
        loss = fit(model, Oc, Ac, rms, epochs=30 if it == 0 else 15)
        use = model
        print(f"DAgger {it}: beta {beta:.2f}  資料 {len(Oc)}  跌倒 {falls}/{max(eps, 1)}  BC loss {loss:.5f}", flush=True)

    # 純網路策略測試 (不用專家)
    if a.task == "jump":
        env.jump_log_all = []
        _orig = env.reset

        def _reset(*k, **kw):
            env.jump_log_all += getattr(env, "jump_log", [])
            return _orig(*k, **kw)
        env.reset = _reset
    O, A, falls, eps = rollout(env, ex, model, rms, 20000, 0.0, rng)
    print(f"BC 策略單獨執行 20000 步: 跌倒 {falls} / {eps} 回合", flush=True)
    if a.task == "jump":
        js = env.jump_log_all + env.jump_log
        ok = [j for j in js if j["flew"]]
        err = np.mean([abs(j["c_max"] - j["h_cmd"]) for j in ok]) * 100 if ok else float("nan")
        print(f"  跳躍指令 {len(js)} 次, 有跳 {len(ok)} 次, 高度平均誤差 {err:.1f} cm", flush=True)

    venv.obs_rms.mean = rms[0].astype(np.float64)
    venv.obs_rms.var = rms[1].astype(np.float64)
    venv.obs_rms.count = float(len(np.concatenate(O_all)))
    venv.save(os.path.join(out, "vecnorm.pkl"))
    model.save(os.path.join(out, "model_bc"))
    print("->", out)


if __name__ == "__main__":
    main()
