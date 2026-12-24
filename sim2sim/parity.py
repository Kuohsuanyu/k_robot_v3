# sim2sim 響應對照：同一策略、同一指令序列，記錄速度／轉速／俯仰／高度／扭力。
# 1) （Isaac Lab 環境） python parity.py physx <檢查點.pt>   2)（MuJoCo 環境） python parity.py mujoco <策略.onnx>   3)（MuJoCo 環境） python parity.py plot
import os, sys, math; import numpy as np; sys.stdout.reconfigure(encoding="utf-8"); H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, "..", "results"); T = 16
def cmd(t): return (1., 0.) if 2 <= t < 6 else (0., .8) if 8 <= t < 12 else (-.6, 0.) if 13 <= t < 15 else (0., 0.)
def ramp(v, c): return v + float(np.clip(c - v, -.04, .04))
if sys.argv[1] == "physx":
    os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"; os.environ["GIT_PYTHON_REFRESH"] = "quiet"; sys.path.insert(0, os.path.join(H, "..", "train")); import torch; from k1_env import *
    c = make_cfg(1, False, 8); use_side(c, torch.load(sys.argv[2], map_location='cpu', weights_only=False)['actor_state_dict']['mlp.0.weight'].shape[1] == 126); c.events = None; c.episode_length_s = 1e4; c.scene.terrain.terrain_type = "plane"; e = K1Env.__new__(K1Env)
    c.scene.terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="generator", terrain_generator=tg.TerrainGeneratorCfg(size=(40., 40.), num_rows=1, num_cols=1, curriculum=False, use_cache=False, sub_terrains={"flat": tg.MeshPlaneTerrainCfg(proportion=1.)}), max_init_terrain_level=0, collision_group=-1, physics_material=sim_utils.PhysxRigidBodyMaterialCfg(friction_combine_mode="multiply", static_friction=1., dynamic_friction=1.))
    e = K1Env(c); e.reset(); e.play = True; D = e.device; N = 8; S = torch.load(sys.argv[2], map_location=D, weights_only=False)["actor_state_dict"]; I = torch.arange(N, device=D); p = torch.zeros(N, 7, device=D); p[:, :3] = e.tr.env_origins; p[:, 2] += .44 + .254 + .002; p[:, 6] = 1; q = torch.tensor([Q0] * N, device=D)
    e.rb.write_root_pose_to_sim_index(root_pose=p, env_ids=I); e.rb.write_root_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=D), env_ids=I); e.rb.write_joint_position_to_sim_index(position=q, joint_ids=e.J, env_ids=I); e.rb.write_joint_velocity_to_sim_index(velocity=0 * q, joint_ids=e.J, env_ids=I)
    for b in (e.act, e.pact, e.ppact, e.eff, e.tbuf, e.cmd, e.bias): b[:] = 0
    e.kps[:] = e.kds[:] = 1; e.str[:] = 1; e.dly[:] = 0; e.cmd[:, 2] = .45; f0 = e._frame; e._frame = lambda n: f0(False); e._get_dones = lambda: (torch.zeros(N, dtype=torch.bool, device=D),) * 2; x = e._frame(False); e.obuf[:] = x[:, None]; e.side[:] = 1.; o = torch.cat([e.obuf.flatten(1)] + ([e.side[:, None]] if e.cfg.side else []), 1); L = []; v = 0.
    def net(o):
        x = (o - S["obs_normalizer._mean"]) / (S["obs_normalizer._std"] + .01)
        for i, k in enumerate((0, 2, 4, 6)): x = x @ S["mlp.%d.weight" % k].T + S["mlp.%d.bias" % k]; x = torch.nn.functional.elu(x) if i < 3 else x
        return x
    y0 = e.rb.data.heading_w.torch.clone(); hold = torch.zeros(N, device=D)
    for k in range(50 * T):
        a, w = cmd(k / 50); v = ramp(v, a); e.cmd[:, 0] = v; y = e.rb.data.heading_w.torch
        if w: hold = y.clone(); e.cmd[:, 1] = w
        else: d = hold - y; e.cmd[:, 1] = (1.2 * torch.atan2(torch.sin(d), torch.cos(d))).clamp(-.8, .8)
        d = e.rb.data; g = d.projected_gravity_b.torch; L.append(torch.stack([d.root_lin_vel_b.torch[:, 0], d.root_ang_vel_b.torch[:, 2], torch.asin((g[:, 0]).clamp(-1, 1)), d.root_pos_w.torch[:, 2] - d.body_pos_w.torch[:, e.WB, 2].mean(1), e.tau[:, 1], e.tau[:, 2]], 1).cpu().numpy())
        with torch.no_grad(): o = e.step(net(o).clamp(-8, 8))[0]["policy"]
    np.save(os.path.join(OUT, "parity_physx.npy"), np.array(L).mean(1)); print("PhysX 完成，環境間最大差", np.array(L).std(1).max(0).round(3), flush=True); os._exit(0)
if sys.argv[1] == "mujoco":
    from policy import *; m = build(terrain("flat", .8)); r = Robot(m); r.reset(); r.d.qpos[2] -= 0; k = Policy(sys.argv[2]); k.reset(); L = []; hold = 0.
    for i in range(50 * T):
        a, w = cmd(i / 50)
        if w: hold = r.yaw()
        k.head = hold; L.append([r.vel()[0], r.gyro()[2], r.pitch(), r.d.qpos[2] - (r.d.xpos[r.w[0]][2] + r.d.xpos[r.w[1]][2]) / 2, r.tau[1], r.tau[2]])
        for _ in range(DEC): r.step(lambda: k.torque(r, (a, w)))
    np.save(os.path.join(OUT, "parity_mujoco.npy"), np.array(L)); print("MuJoCo 完成")
if sys.argv[1] == "plot":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; plt.rcParams.update({"font.sans-serif": ["Microsoft JhengHei"], "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec", "axes.edgecolor": "#d0d0d0", "xtick.color": "#666666", "ytick.color": "#666666", "figure.dpi": 130})
    P, M = np.load(os.path.join(OUT, "parity_physx.npy")), np.load(os.path.join(OUT, "parity_mujoco.npy")); t = np.arange(len(P)) / 50; f, ax = plt.subplots(2, 3, figsize=(13, 5.6), sharex=True); C = np.array([cmd(x) for x in t])
    for i, (a, n, s) in enumerate(zip(ax.flat, ("前進速度 (m/s)", "轉向角速度 (rad/s)", "俯仰角 (°)", "髖到輪高度 (m)", "左膝扭力 (N·m)", "左輪扭力 (N·m)"), (1, 1, 57.3, 1, 1, 1))):
        if i < 2: a.plot(t, C[:, i], color="#999999", lw=1, ls="--", label="指令")
        a.plot(t, s * P[:, i], color="#257de0", lw=2, label="Isaac Lab（PhysX）"); a.plot(t, s * M[:, i], color="#f47230", lw=1.4, label="MuJoCo"); a.set_title(n + "　均方根差 %.3g" % (s * np.sqrt(np.mean((P[:, i] - M[:, i])[50:] ** 2))), loc="left", fontsize=10.5); a.set_xlabel("秒" if i > 2 else "")
    ax[0, 0].legend(frameon=False, fontsize=8.5); f.tight_layout(); g = os.path.join(H, "..", "report", "img", "sim2sim響應.png"); f.savefig(g); print(g, "均方根差", np.sqrt(np.mean((P - M)[50:] ** 2, 0)).round(3))
