# K1 v7 Isaac Lab（ovphysx，無 Kit）訓練環境。架構沿用 isaaclab_tasks 的 anymal_c_direct；
# 獎勵與隨機化參考 limxdynamics/tron1-rl-isaacgym（輪足 WF）與 MarcDcls/mjlab_upkie；觸階抬腿引導參考 CTBC（arXiv 2509.02986）
from __future__ import annotations
import math, os
import numpy as np, torch
import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
import isaaclab.terrains as tg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm, SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab_ov.physics import OvPhysxCfg
H = os.path.dirname(os.path.abspath(__file__)); JN = ["hip_L", "knee_L", "wheel_L", "hip_R", "knee_R", "wheel_R"]; Q0 = [.812756, -1.62551, 0.] * 2
RPM = 2 * math.pi / 60; M04, M03 = (96., 40., 167 * RPM, 200 * RPM), (48., 20., 180 * RPM, 195 * RPM)      # 與 sim2sim/mjsim.py 相同
S = tg.TerrainGeneratorCfg
TF = .6      # CTBC：前饋抬腿週期 0.6 s，a_ff = ½(1−cos(2πt/T))，膝幅度＝髖的兩倍
def stairs_up(difficulty, cfg): from isaaclab.terrains.trimesh.mesh_terrains import inverted_pyramid_stairs_terrain as g; c = cfg.copy(); c.step_width = .50 - .22 * difficulty; return g(difficulty, c)      # CTBC：階越高、踏面越窄（50→28 cm）
def stairs_steep(difficulty, cfg): from isaaclab.terrains.trimesh.mesh_terrains import inverted_pyramid_stairs_terrain as g; c = cfg.copy(); c.step_width = .36 - .19 * difficulty; return g(difficulty, c)      # 踏面 36→17 cm、階高 6→17 cm：坡度 9°→45°
def terrains(stage):
    up, dn, box, rnd = tg.MeshInvertedPyramidStairsTerrainCfg, tg.MeshPyramidStairsTerrainCfg, tg.MeshRandomGridTerrainCfg, tg.HfRandomUniformTerrainCfg; su, sd = tg.HfInvertedPyramidSlopedTerrainCfg, tg.HfPyramidSlopedTerrainCfg
    flat = tg.MeshPlaneTerrainCfg; st = lambda c, p, h, w=.30: c(proportion=p, step_height_range=h, step_width=w, platform_width=3., border_width=.5); sl = lambda c, p, a: c(proportion=p, slope_range=(0., a), platform_width=2., border_width=.25)
    T = {1: dict(flat=flat(proportion=.7), rnd=rnd(proportion=.3, noise_range=(0., .03), noise_step=.005, border_width=.25)),
         2: dict(flat=flat(proportion=.15), rnd=rnd(proportion=.15, noise_range=(0., .06), noise_step=.01, border_width=.25), box=box(proportion=.15, grid_width=.45, grid_height_range=(.0, .08), platform_width=2.), su=sl(su, .20, .80), sd=sl(sd, .15, .70), up=st(up, .15, (.01, .08), .35), dn=st(dn, .05, (.01, .08), .35)),
         3: dict(flat=flat(proportion=.10), rnd=rnd(proportion=.05, noise_range=(0., .06), noise_step=.01, border_width=.25), su=sl(su, .15, 1.), sd=sl(sd, .10, .80), box=box(proportion=.10, grid_width=.45, grid_height_range=(.02, .14), platform_width=2.), up=st(up, .40, (.04, .20)), dn=st(dn, .10, (.03, .16))),
         4: dict(flat=flat(proportion=.08), rnd=rnd(proportion=.05, noise_range=(0., .06), noise_step=.01, border_width=.25), su=sl(su, .15, 1.), sd=sl(sd, .10, .80), box=box(proportion=.07, grid_width=.45, grid_height_range=(.02, .14), platform_width=2.), up=st(up, .30, (.04, .20)), up2=st(up, .15, (.06, .17)), dn=st(dn, .10, (.03, .18)))}[stage]
    if stage >= 3: T["up"].function = stairs_up
    if stage == 4: T["up2"].function = stairs_steep
    return S(size=(8., 8.), border_width=15., num_rows=10, num_cols=20, horizontal_scale=.1, vertical_scale=.005, slope_threshold=None, use_cache=False, curriculum=True, sub_terrains=T)


@configclass
class SceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="generator", terrain_generator=terrains(1), max_init_terrain_level=2, collision_group=-1, physics_material=sim_utils.PhysxRigidBodyMaterialCfg(friction_combine_mode="multiply", restitution_combine_mode="multiply", static_friction=1., dynamic_friction=1.), debug_vis=False)
    robot = ArticulationCfg(prim_path="{ENV_REGEX_NS}/Robot", spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(H, "usd", "k1_v7.usda"), activate_contact_sensors=True), init_state=ArticulationCfg.InitialStateCfg(pos=(0, 0, .70), joint_pos=dict(zip(JN, Q0))), soft_joint_pos_limit_factor=1.,
        actuators={"leg": ImplicitActuatorCfg(joint_names_expr=["hip_.", "knee_."], stiffness=0., damping=0., armature=.04, joint_effort_limit=200.), "wheel": ImplicitActuatorCfg(joint_names_expr=["wheel_."], stiffness=0., damping=0., armature=.02, joint_effort_limit=200.)})
    contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/[^/]*", history_length=4, update_period=0., track_air_time=True)
    scan = RayCasterCfg(prim_path="{ENV_REGEX_NS}/Robot/base_link", offset=RayCasterCfg.OffsetCfg(pos=(.3, 0, 20.)), ray_alignment="yaw", pattern_cfg=patterns.GridPatternCfg(resolution=.1, size=[1.2, .8]), debug_vis=False, mesh_prim_paths=["/World/ground"])


@configclass
class EventCfg:
    mat = EventTerm(func=mdp.randomize_rigid_body_material, mode="startup", params=dict(asset_cfg=SceneEntityCfg("robot", body_names=".*"), static_friction_range=(.12, 1.6), dynamic_friction_range=(.12, 1.5), restitution_range=(0., .1), num_buckets=128, make_consistent=True))
    mass = EventTerm(func=mdp.randomize_rigid_body_mass, mode="startup", params=dict(asset_cfg=SceneEntityCfg("robot", body_names="base_link"), mass_distribution_params=(-2., 4.), operation="add"))


@configclass
class K1Cfg(DirectRLEnvCfg):
    episode_length_s = 20.; decimation = 4; action_space = 6; frame = 25; hist = 5; perceive = False; side = False; observation_space = 125; state_space = 0; stage = 1
    sim: SimulationCfg = SimulationCfg(dt=.005, render_interval=4, physics=OvPhysxCfg(bounce_threshold_velocity=.5, friction_correlation_distance=.025, friction_offset_threshold=.04, gpu_max_rigid_patch_count=2 ** 19, gpu_found_lost_pairs_capacity=2 ** 20, gpu_found_lost_aggregate_pairs_capacity=2 ** 22, gpu_total_aggregate_pairs_capacity=2 ** 20))
    scene: SceneCfg = SceneCfg(num_envs=2048, env_spacing=4.)
    events: EventCfg = EventCfg()
    vx = (-1., 1.); wz = (-1., 1.); h = (.36, .54); push = .6; kff = (0, 1); amp = 0.      # 前饋：amp 幅度(rad)；kff 退火起訖（控制步）
    rew = dict(lin=2., yaw=1., alive=1., vz=-.3, wxy=-.1, ori=-5., height=-15., split=-6., torque=-1.2e-4, acc=-2.5e-7, rate=-.02, smooth=-.01, limit=-5., contact=-2., vy=-.5, sat=-.02, fly=-1., lift=0., prog=0., fall=-10.)

def make_cfg(stage, perceive=False, n=2048):      # 不能寫成 configclass 的方法：會被當成欄位
    s = K1Cfg(); s.stage, s.perceive = stage, perceive; s.scene.num_envs = n; s.scene.terrain.terrain_generator = terrains(stage); s.scene.terrain.max_init_terrain_level = 2 if stage < 3 else 3; s.observation_space = s.frame * s.hist + (117 if perceive else 0)
    if stage >= 3: s.rew = dict(s.rew, split=-1.5, height=-6., fly=-.3, lift=2., ori=-3., rate=-.01); s.amp = .30; s.h = (.42, .54); s.rew['prog'] = 1.5 if stage >= 4 else 0.; use_side(s, stage >= 4)
    return s

def use_side(c, on): c.observation_space += int(on) - int(c.side); c.side = bool(on)      # 慣用腳輸入：正對階梯、兩輪同時頂住時決定先抬哪腳（打破左右對稱）
def load_event(env, env_ids, asset_cfg, kg):      # 一半空載（±2 kg）、一半載物（2～kg）；載物的重心偏移和重量成比例
    a = env.scene[asset_cfg.name]; b = asset_cfg.body_ids; D = a.device; N = env.num_envs; u = lambda lo, hi: torch.rand(N, 1, device=D) * (hi - lo) + lo; p = torch.where(u(0., 1.) < .5, u(-2., 2.), u(2., kg)); ids = torch.arange(N, device=D)
    m0 = a.data.body_mass.torch[:, b].clone(); I0 = a.data.body_inertia.torch[:, b].clone(); c0 = a.data.body_com_pose_b.torch[:, b].clone(); m = m0 + p; f = (p / m).clamp(min=0); c0[:, 0, :3] += f * torch.cat([u(-.10, .10), u(-.06, .06), u(-.05, .30)], 1) + torch.cat([u(-.01, .01) for _ in range(3)], 1)
    a.set_masses_index(masses=m, body_ids=b, env_ids=ids); a.set_inertias_index(inertias=I0 * (m / m0)[..., None], body_ids=b, env_ids=ids); a.set_coms_index(coms=c0, body_ids=b, env_ids=ids); print("載重：原重 %.2f kg，平均 +%.2f，空載比例 %.2f，最重 +%.1f kg，重心 z %.3f～%.3f" % (m0.mean(), p.mean(), (p < 2).float().mean(), p.max(), c0[:, 0, 2].min(), c0[:, 0, 2].max()), flush=True)
def payload(c, kg):      # 負重強化：4 kg 以下均勻加重；超過 4 kg 用上面的混合分布
    c.events.mass.params["mass_distribution_params"] = (-2., kg)
    if kg > 4: c.events.mass = EventTerm(func=load_event, mode="startup", params=dict(asset_cfg=SceneEntityCfg("robot", body_names="base_link"), kg=kg))

class K1Env(DirectRLEnv):
    cfg: K1Cfg
    def __init__(s, cfg, render_mode=None, **k):
        super().__init__(cfg, render_mode, **k); s.rb, s.cs, s.tr, s.hs = [s.scene[n] for n in ("robot", "contact", "terrain", "scan")]; N, D = s.num_envs, s.device; T = lambda v: torch.tensor(v, device=D, dtype=torch.float)
        s.J = [s.rb.joint_names.index(n) for n in JN]; s.leg = [0, 1, 3, 4]; s.whl = [2, 5]; s.B = {n: i for i, n in enumerate(s.rb.body_names)}; s.WB = [s.B["wheel_L"], s.B["wheel_R"]]; cn = list(s.cs.body_names); s.CW = [cn.index("wheel_L"), cn.index("wheel_R")]; s.CO = [i for i, n in enumerate(cn) if not n.startswith("wheel")]; s.CB = cn.index("base_link")
        m = T([M04, M04, M03] * 2); s.tpk, trt, w1, s.w0 = m.T; s.kt = trt / (s.w0 - w1); s.q0 = T(Q0); s.KP = T([150., 150., 0.] * 2); s.KD = T([6., 6., 1.5] * 2); s.fr = T([.2, .2, .1] * 2); s.scale = T([.4, .4, 10.] * 2); s.lo, s.hi = T([.0872665, -2.44346, -1e9] * 2), T([1.74533, -.663225, 1e9] * 2)
        z = lambda *a: torch.zeros(*a, device=D); s.act, s.pact, s.ppact, s.tau, s.cmd, s.head = z(N, 6), z(N, 6), z(N, 6), z(N, 6), z(N, 3), z(N); s.obuf = z(N, cfg.hist, cfg.frame); s.kps, s.kds, s.str = torch.ones(N, 1, device=D), torch.ones(N, 1, device=D), torch.ones(N, 6, device=D); s.dly = torch.zeros(N, dtype=torch.long, device=D); s.tbuf = z(N, 5, 6); s.bias = z(N, 2); s.ph = z(N, 2); s.eff = z(N, 6); s.kf = 0.; s.climb = torch.zeros(N, dtype=torch.bool, device=D); s.tmr = z(N); s.ptmr = z(N) + 5; s.pdq = z(N, 6); s.dist0 = z(N, 2); s.cmdint = z(N); s.play = False
        s.sums = {k: z(N) for k in cfg.rew}; p = np.cumsum([c.proportion for c in cfg.scene.terrain.terrain_generator.sub_terrains.values()]); p = p / p[-1]; nc = cfg.scene.terrain.terrain_generator.num_cols; s.names = list(cfg.scene.terrain.terrain_generator.sub_terrains); s.col = torch.tensor([int(np.min(np.where(i / nc + .001 < p)[0])) for i in range(nc)], device=D); s.err = z(N, 2); s.nst = z(N); s.side = torch.where(torch.rand(N, device=D) < .5, 1., -1.); s.climb = torch.tensor([n in ("up", "up2", "box") for n in s.names], device=D)
    # ---- 控制
    def _pre_physics_step(s, a):
        s.ppact, s.pact, s.act = s.pact, s.act, a.clamp(-8, 8); s.eff = s.act.clone(); c = s.cfg; s.kf = 0.
        if c.amp > 0 and not s.play:
            s.kf = float(np.clip((c.kff[1] - s.common_step_counter) / max(1, c.kff[1] - c.kff[0]), 0, 1)); u = s.kf * c.amp * .5 * (1 - torch.cos(2 * math.pi * s.ph / TF)) / .4
            for j, k in ((0, 0), (1, 3)): s.eff[:, k] += u[:, j]; s.eff[:, k + 1] -= 2 * u[:, j]
    def _state(s): d = s.rb.data; return d.joint_pos.torch[:, s.J], d.joint_vel.torch[:, s.J]
    def _apply_action(s):
        q, dq = s._state(); t = s.q0 + s.eff * s.scale; t[:, s.leg] = torch.minimum(torch.maximum(t[:, s.leg], s.lo[s.leg]), s.hi[s.leg]); tau = s.KP * s.kps * (t - q) - s.KD * s.kds * dq; tau[:, s.whl] = (s.KD * s.kds)[:, s.whl] * (s.eff[:, s.whl] * s.scale[s.whl] - dq[:, s.whl])
        lim = torch.where(tau * dq > 0, torch.minimum((s.kt * (s.w0 - dq.abs())).clamp(min=0), s.tpk), s.tpk); s.want = tau; tau = torch.minimum(torch.maximum(tau, -lim), lim); s.tbuf = torch.roll(s.tbuf, 1, 1); s.tbuf[:, 0] = tau; s.tau = s.tbuf[torch.arange(s.num_envs, device=s.device), s.dly]
        out = s.tau * s.str - s.fr * torch.tanh(dq / .1); s.rb.set_joint_effort_target_index(target=out, joint_ids=s.J)
    # ---- 觀測（單幀 25 維 × 歷史）
    def _frame(s, noisy):
        d = s.rb.data; q, dq = s._state(); g, w = d.projected_gravity_b.torch, d.root_ang_vel_b.torch; n = (lambda x, k: x + (2 * torch.rand_like(x) - 1) * k) if noisy else (lambda x, k: x)
        g = n(g, .03); g = torch.cat([g[:, :1] + (s.bias[:, :1] if noisy else 0), g[:, 1:2] + (s.bias[:, 1:] if noisy else 0), g[:, 2:]], 1); c = torch.stack([s.cmd[:, 0], s.cmd[:, 1], (s.cmd[:, 2] - .45) * 5], 1)
        return torch.cat([n(w, .15) * .25, g, c, n(q[:, s.leg], .015) - s.q0[s.leg], n(dq, .5) * .05, s.eff], 1)
    def _heights(s): return (s.hs.data.pos_w.torch[:, 2:3] - s.hs.data.ray_hits_w.torch[..., 2] - .70).nan_to_num(0.).clamp(-1, 1)
    def _get_observations(s):
        s._commands(); f = s._frame(True); new = s.episode_length_buf <= 1; s.obuf = torch.roll(s.obuf, 1, 1); s.obuf[:, 0] = f
        if new.any(): s.obuf[new] = f[new][:, None]
        d = s.rb.data; hs = s._heights(); fz = s.cs.data.net_normal_forces_w.torch[:, s.CW].flatten(1) / 200.; z = d.body_pos_w.torch[:, s.WB, 2] - d.root_pos_w.torch[:, 2:3]; o = s.obuf.flatten(1)
        if s.cfg.perceive: o = torch.cat([o, (hs + .04 * (torch.rand_like(hs) - .5)) * 2], 1)
        X = [s.side[:, None]] if s.cfg.side else []; o = torch.cat([o] + X, 1)
        return dict(policy=o, critic=torch.cat([s._frame(False), d.root_lin_vel_b.torch, fz.clamp(-5, 5), z, s.kps, s.kds, s.tau / 50., hs * 2, s.ph / TF, s.kps * 0 + s.kf] + X, 1))
    # ---- 指令：平地自由轉向；地形上保持航向往前
    def _sample(s, i):
        n = len(i); u = lambda a, b: torch.rand(n, device=s.device) * (b - a) + a; c = s.cfg; free = s.terr[i] <= s.nfree; vx = torch.where(free, u(*c.vx), u(.3, max(.8, c.vx[1]))); st = torch.rand(n, device=s.device) < .08; s.cmd[i, 0] = torch.where(st, 0. * vx, vx); s.wfree[i] = torch.where(st | ~free, 0. * vx, u(*c.wz)); s.useh[i] = ~free; s.cmd[i, 2] = u(*c.h); s.tmr[i] = u(4., 10.)
    def _commands(s):
        if s.play: return
        s.tmr -= s.step_dt; i = (s.tmr < 0).nonzero().flatten()
        if len(i): s._sample(i)
        w = s.wfree.clone(); y = s.rb.data.heading_w.torch; e = torch.atan2(torch.sin(s.head - y), torch.cos(s.head - y)); s.cmd[:, 1] = torch.where(s.useh, (1.2 * e).clamp(-.8, .8), w); s.cmdint += s.cmd[:, 0].abs() * s.step_dt
        s.ptmr -= s.step_dt; i = (s.ptmr < 0).nonzero().flatten()
        if len(i):
            v = torch.cat([s.rb.data.root_lin_vel_w.torch[i], s.rb.data.root_ang_vel_w.torch[i]], 1); v[:, :2] += (2 * torch.rand(len(i), 2, device=s.device) - 1) * s.cfg.push; s.rb.write_root_velocity_to_sim_index(root_velocity=v, env_ids=i); s.ptmr[i] = 4 + 6 * torch.rand(len(i), device=s.device)
    # ---- 獎勵
    def _get_rewards(s):
        d = s.rb.data; v, w, g = d.root_lin_vel_b.torch, d.root_ang_vel_b.torch, d.projected_gravity_b.torch; q, dq = s._state(); F = s.cs.data.net_normal_forces_w.torch; Fw = F[:, s.CW]; p = d.body_pos_w.torch[:, s.WB]; root = d.root_pos_w.torch; y = d.heading_w.torch; f = torch.stack([torch.cos(y), torch.sin(y)], 1); hd = torch.where(s.useh, s.head, y) if s.cfg.stage >= 4 else y; vf = (d.root_lin_vel_w.torch[:, :2] * torch.stack([torch.cos(hd), torch.sin(hd)], 1)).sum(1)      # 第四關起：地形上沿「目標方向」算速度，掉頭開下樓梯拿不到分
        ev, ew = (s.cmd[:, 0] - vf), (s.cmd[:, 1] - w[:, 2]); fxy, fz = Fw[..., :2].norm(dim=-1), Fw[..., 2].abs(); 
        if s.cfg.amp > 0:      # 觸階觸發：最近 3 個物理步的水平接觸力都朝後且夠大；一次只抬一腿，選力較大的
            Fh = s.cs.data.net_normal_forces_w_history.torch[:, :3][:, :, s.CW]; bk = -(Fh[..., :2] * f[:, None, None]).sum(-1); st = ((bk > 40.) & (bk > .5 * Fh[..., 2].abs())).all(1); s.ph = (s.ph - s.step_dt).clamp(min=0); free = (s.ph <= 0).all(1) & (s.climb[s.terr] if s.climb.numel() == len(s.names) else False); lf = torch.where(st, bk.mean(1), torch.zeros_like(s.ph)); w0 = torch.where(st.all(1) & s.cfg.side, (s.side < 0).long(), lf.argmax(1)); go = free & st.any(1); s.ph[go, w0[go]] = TF
        vwz = d.body_lin_vel_w.torch[:, s.WB, 2]; air = (Fw.norm(dim=-1) < 1.)
        hh = root[:, 2] - p[..., 2].mean(1); sp = ((p[:, 0, :2] - p[:, 1, :2]) * f).sum(1); acc = (dq - s.pdq) / s.step_dt; s.pdq = dq.clone(); L = s.leg; out = (s.lo[L] + .05 - q[:, L]).clamp(min=0) + (q[:, L] - s.hi[L] + .05).clamp(min=0); con = (F[:, s.CO].norm(dim=-1) > 1.).float()
        r = dict(lin=torch.exp(-ev ** 2 / .16), yaw=torch.exp(-ew ** 2 / .2), alive=torch.ones_like(ev), vz=v[:, 2] ** 2, wxy=(w[:, :2] ** 2).sum(1), ori=(g[:, :2] ** 2).sum(1), height=(hh - s.cmd[:, 2]) ** 2, split=sp ** 2, torque=(s.tau ** 2).sum(1), acc=(acc ** 2).sum(1).clamp(max=1e6), rate=((s.act - s.pact) ** 2).sum(1), smooth=((s.act - 2 * s.pact + s.ppact) ** 2).sum(1), limit=out.sum(1), contact=con.sum(1), vy=v[:, 1] ** 2, sat=((s.want.abs() / s.tpk - 1).clamp(0, 2)).sum(1), fly=air.all(1).float(), lift=((s.ph > TF / 2) * vwz.clamp(0, 1.)).sum(1), prog=(vf / s.cmd[:, 0].abs().clamp(min=.2)).clamp(-1., 1.) * (s.useh & (s.cmd[:, 0] > .1)).float(), fall=s.reset_terminated.float() / s.step_dt)      # prog：沿目標方向的進度，停住也有梯度（Extreme Parkour 的 tracking_goal_vel）
        s.err += torch.stack([ev.abs(), ew.abs()], 1); s.nst += 1; tot = 0
        for k, x in r.items(): x = x * s.cfg.rew[k] * s.step_dt; s.sums[k] += x; tot = tot + x
        return tot
    def _get_dones(s):
        d = s.rb.data; hh = d.root_pos_w.torch[:, 2] - d.body_pos_w.torch[:, s.WB, 2].mean(1); base = s.cs.data.net_normal_forces_w.torch[:, s.CB].norm(dim=-1) > 1.; bad = (d.projected_gravity_b.torch[:, 2] > -.5) | (hh < .15) | base | ~torch.isfinite(d.root_pos_w.torch).all(1); return bad, s.episode_length_buf >= s.max_episode_length - 1
    @property
    def terr(s): return s.col[s.tr.terrain_types]
    @property
    def nfree(s): return -1 if "flat" not in s.names else (1 if s.cfg.stage == 1 else 0)
    def _reset_idx(s, i):
        if i is None: i = torch.arange(s.num_envs, device=s.device)
        i = torch.as_tensor(i, device=s.device, dtype=torch.long); n = len(i); d = s.rb.data; D = s.device
        if not hasattr(s, "wfree"): s.wfree = torch.zeros(s.num_envs, device=D); s.useh = torch.zeros(s.num_envs, dtype=torch.bool, device=D)
        dist = (d.root_pos_w.torch[i, :2] - s.dist0[i]).norm(dim=1); lg = {}
        if s.common_step_counter > 0 and not s.play:
            free = s.terr[i] <= s.nfree; ok = s.reset_time_outs[i]; e = s.err[i, 0] / s.nst[i].clamp(min=1); up = torch.where(free, ok & (e < .25), dist > 4.); dn = torch.where(free, ~ok, dist < .4 * s.cmdint[i]) & ~up; s.tr.update_env_origins(i, up, dn); lv = s.tr.terrain_levels.float()
            for k, nm in enumerate(s.names):
                m = s.terr == k
                if m.any(): lg["level/" + nm] = lv[m].mean().item()
            nn = s.nst[i].clamp(min=1); lg["m/kff"] = s.kf; lg["m/swing"] = (s.ph > 0).any(1)[s.climb[s.terr]].float().mean().item(); lg["m/dz"] = (s.rb.data.body_pos_w.torch[:, s.WB, 2].diff(dim=1).abs().flatten()[(s.ph > .15).any(1) & (s.ph < .45).all(1)].mean().nan_to_num(0.)).item(); lg["m/err_v"], lg["m/err_w"], lg["m/fall"] = (s.err[i, 0] / nn).mean().item(), (s.err[i, 1] / nn).mean().item(), s.reset_terminated[i].float().mean().item()
            for k in s.sums: lg["r/" + k] = (s.sums[k][i] / (nn * s.step_dt)).mean().item()
        for k in s.sums: s.sums[k][i] = 0
        s.rb.reset(i); super()._reset_idx(i)
        if n == s.num_envs and not s.play: s.episode_length_buf[:] = torch.randint_like(s.episode_length_buf, high=int(s.max_episode_length))
        u = lambda a, b, *k: torch.rand(n, *k, device=D) * (b - a) + a; yaw = u(-math.pi, math.pi); al = (s.terr[i] > s.nfree) & (u(0., 1.) < .6) & (s.cfg.stage >= 4); yaw = torch.where(al, (yaw / (math.pi / 2)).round() * (math.pi / 2) + u(-.09, .09), yaw); pt = u(-.12, .12); rl = u(-.05, .05); cy, sy, cp, sp, cr, sr = torch.cos(yaw / 2), torch.sin(yaw / 2), torch.cos(pt / 2), torch.sin(pt / 2), torch.cos(rl / 2), torch.sin(rl / 2)
        quat = torch.stack([sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy], 1)      # xyzw
        h = u(.36, .54); a = torch.acos(h / .64); q = torch.zeros(n, 6, device=D); q[:, 0] = q[:, 3] = a; q[:, 1] = q[:, 4] = -2 * a; q[:, s.leg] += u(-.05, .05, 4); q[:, s.leg] = torch.minimum(torch.maximum(q[:, s.leg], s.lo[s.leg] + .01), s.hi[s.leg] - .01); o = s.tr.env_origins[i]; p = torch.cat([o[:, :2] + u(-.3, .3, 2), o[:, 2:] + h[:, None] + .254 + .03], 1)
        s.rb.write_root_pose_to_sim_index(root_pose=torch.cat([p, quat], 1), env_ids=i); s.rb.write_root_velocity_to_sim_index(root_velocity=torch.cat([u(-.3, .3, 2), torch.zeros(n, 1, device=D), u(-.2, .2, 3)], 1), env_ids=i); s.rb.write_joint_position_to_sim_index(position=q, joint_ids=s.J, env_ids=i); s.rb.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), joint_ids=s.J, env_ids=i)
        for b in (s.act, s.pact, s.ppact, s.tau, s.tbuf, s.pdq, s.ph, s.eff, s.err, s.nst, s.cmdint): b[i] = 0
        s.dist0[i] = p[:, :2]; s.head[i] = yaw; s.kps[i] = u(.85, 1.15, 1); s.kds[i] = u(.85, 1.15, 1); s.str[i] = u(.9, 1.1, 6); s.bias[i] = u(-.02, .02, 2); s.dly[i] = torch.randint(0, 4, (n,), device=D); s.side[i] = torch.where(torch.rand(n, device=D) < .5, 1., -1.); s.ptmr[i] = u(3, 8)
        if not s.play: s._sample(i)
        s.extras["log"] = lg
