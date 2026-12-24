# 第三代訓練（遙控搶斷＋收斂難度，見 k1_v3.py）：python train3.py --name v3a --iters 800 --load runs\v2b\model_100.pt
import argparse, os, sys, json
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES"); os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet"); sys.stdout.reconfigure(encoding="utf-8", errors="replace"); p = argparse.ArgumentParser()
for a, t, d in (("iters", int, 2000), ("n", int, 4096), ("seed", int, 1), ("lr", float, 3e-4), ("std", float, .3), ("sym", float, .5), ("pay", float, 12.), ("rc", float, .35), ("push", float, .6), ("hold", float, -1.5)): p.add_argument("--" + a, type=t, default=d)
p.add_argument("--name", default="v3a"); p.add_argument("--load", default=r"runs\v2b\model_100.pt"); p.add_argument("--check", action="store_true", help="只驗證：第 0 輪輸出要和舊策略相同、鏡射兩次要還原"); a = p.parse_args(); H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import torch, k1_v2 as V, k1_v3 as V3
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlSymmetryCfg, RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
M = lambda **k: RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True, **k)
g = RslRlOnPolicyRunnerCfg(seed=a.seed, num_steps_per_env=24, max_iterations=a.iters, save_interval=100, experiment_name="k1v2", obs_groups={"actor": ["policy", "height"], "critic": ["critic"]}, clip_actions=8., actor=M(class_name="k1_v2:EstActor", distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=.8)), critic=M(),
    algorithm=RslRlPpoAlgorithmCfg(class_name="k1_v2:EstPPO", value_loss_coef=1., use_clipped_value_loss=True, clip_param=.2, entropy_coef=.004, num_learning_epochs=5, num_mini_batches=4, learning_rate=a.lr, schedule="adaptive", gamma=.99, lam=.95, desired_kl=.01, max_grad_norm=1., symmetry_cfg=RslRlSymmetryCfg(use_data_augmentation=True, use_mirror_loss=True, mirror_loss_coeff=a.sym, data_augmentation_func="k1_v2:augment")))
c = V3.make_cfg3(a.n, a.pay, a.rc, a.push, a.hold); c.seed = a.seed; env = V3.K1Env3(c); w = RslRlVecEnvWrapper(env, clip_actions=8.); print("地形", env.names, "觀測", {k: tuple(v.shape) for k, v in w.get_observations().items()}, flush=True)
out = os.path.join(H, "runs", a.name); os.makedirs(out, exist_ok=True); D = g.to_dict() if hasattr(g, "to_dict") else __import__("isaaclab.utils", fromlist=["to_dict"]).to_dict(g); json.dump(dict(arch="v3", rc=a.rc, push=a.push, hold=a.hold, n=a.n, rew=c.rew, load=a.load, pay=a.pay, steep=True), open(os.path.join(out, "cfg.json"), "w")); r = OnPolicyRunner(w, D, log_dir=out, device="cuda:0"); V.warm(r.alg, a.load if os.path.isabs(a.load) else os.path.join(H, a.load), a.std)
if a.check:
    import numpy as np; O = w.get_observations(); x = torch.cat([O["policy"], O["height"]], 1); y = r.alg._raw_actor(O).detach().cpu().numpy(); m = V.augment(None, O, r.alg._raw_actor(O))[0]; m2 = V.augment(None, m[len(x):], None)[0][len(x):]; print("鏡射兩次最大差", {k: float((m2[k] - O[k]).abs().max()) for k in ("policy", "height", "est", "critic")})
    r.export_policy_to_onnx(out, "check.onnx"); np.savez(os.path.join(out, "check.npz"), x=x.cpu().numpy(), y=y, old=a.load); print("接著（MuJoCo 環境） 執行 check_v2.py 比對 ONNX")
    r.learn(num_learning_iterations=3); print("CHECK OK", flush=True); os._exit(0)
r.learn(num_learning_iterations=a.iters, init_at_random_ep_len=True); r.save(os.path.join(out, "final.pt")); print("DONE；用 export2.py 轉 ONNX", flush=True); os._exit(0)
