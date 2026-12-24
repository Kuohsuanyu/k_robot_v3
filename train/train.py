# 訓練：python train.py --stage 1 --iters 600 --name s1 [--load runs\s1\model_599.pt] [--perceive] [--n 2048]
import argparse, os, sys, time, json
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES"); os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet"); sys.stdout.reconfigure(encoding="utf-8", errors="replace"); p = argparse.ArgumentParser()
for a, t, d in (("stage", int, 1), ("iters", int, 600), ("n", int, 2048), ("seed", int, 1), ("lr", float, 1e-3), ("std", float, 0.), ("hours", float, 9.)): p.add_argument("--" + a, type=t, default=d)
p.add_argument("--name", default="s1"); p.add_argument("--load"); p.add_argument("--perceive", action="store_true"); p.add_argument("--arm", action="store_true"); p.add_argument("--pay", type=float, default=4.); p.add_argument("--noff", action="store_true"); p.add_argument("--sym", type=float, default=0., help="左右對稱：資料增強＋鏡射損失權重（0＝不用）"); a = p.parse_args(); H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import torch
from k1_env import make_cfg, K1Env, payload
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlSymmetryCfg, RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
def agent(a):
    M = lambda **k: RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True, **k)
    return RslRlOnPolicyRunnerCfg(seed=a.seed, num_steps_per_env=24, max_iterations=a.iters, save_interval=100, experiment_name="k1", obs_groups={"actor": ["policy"], "critic": ["critic"]}, clip_actions=8., actor=M(distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=.8)), critic=M(),
        algorithm=RslRlPpoAlgorithmCfg(value_loss_coef=1., use_clipped_value_loss=True, clip_param=.2, entropy_coef=.004, num_learning_epochs=5, num_mini_batches=4, learning_rate=a.lr, schedule="adaptive", gamma=.99, lam=.95, desired_kl=.01, max_grad_norm=1., symmetry_cfg=RslRlSymmetryCfg(use_data_augmentation=True, use_mirror_loss=True, mirror_loss_coeff=a.sym, data_augmentation_func="sym:augment") if a.sym > 0 else None))
if __name__ == "__main__":
    c = make_cfg(a.stage, a.perceive, a.n); c.seed = a.seed; payload(c, a.pay); c.kff = (0, 1) if a.noff else (int(.4 * a.iters * 24), int(.7 * a.iters * 24)); exec('c.scene.robot.spawn.usd_path = os.path.join(H, "usd", "k1_v7_arm.usda")') if a.arm else None; env = K1Env(c); print("關節", env.rb.joint_names, "剛體", env.rb.body_names, "接觸", env.cs.body_names, "地形", env.names, flush=True); w = RslRlVecEnvWrapper(env, clip_actions=8.)
    out = os.path.join(H, "runs", a.name); os.makedirs(out, exist_ok=True); g = agent(a); D = g.to_dict() if hasattr(g, "to_dict") else __import__("isaaclab.utils", fromlist=["to_dict"]).to_dict(g); json.dump(dict(stage=a.stage, perceive=a.perceive, n=a.n, rew=c.rew), open(os.path.join(out, "cfg.json"), "w")); r = OnPolicyRunner(w, D, log_dir=out, device="cuda:0")
    if a.load:      # 前一關的權重；輸入變寬時（加掃描、加特權資訊）新欄位權重補 0
        P = torch.load(a.load if os.path.isabs(a.load) else os.path.join(H, a.load), weights_only=False, map_location="cuda:0")
        for k, net in (("actor_state_dict", r.alg._raw_actor), ("critic_state_dict", r.alg._raw_critic)):
            new = net.state_dict()
            for n, v in P[k].items():
                if v.shape == new[n].shape: new[n] = v
                else: w = torch.ones_like(new[n]) if n.endswith(("_var", "_std")) else torch.zeros_like(new[n]); w[..., : v.shape[-1]] = v; new[n] = w; print("擴充", k, n, tuple(v.shape), "→", tuple(w.shape))
                if n.endswith("count"): new[n] = torch.clamp(v, max=2 * 10 ** 7)
                if n == "distribution.std_param" and a.std > 0: new[n] = v.clamp(min=a.std)
            net.load_state_dict(new)
    r.learn(num_learning_iterations=a.iters, init_at_random_ep_len=True); r.save(os.path.join(out, "final.pt")); r.export_policy_to_onnx(out, "policy.onnx"); print("DONE", flush=True); os._exit(0)
