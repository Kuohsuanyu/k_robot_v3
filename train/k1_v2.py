# K1 第二代訓練架構（在 k1_env.py 上擴充，舊檔不動）
#  1. 狀態估測器：由 0.2 秒本體感測歷史推估「速度、機身高度、輪子離地、打滑、接觸力方向」。想法來自 RAIWAY（arXiv 2610.33172）的
#     接觸資訊特權學習；這裡簡化成直接監督，不用它的 LSTM 老師網路。
#  2. 前方地形高度：1.2×0.8 m、間隔 10 cm，含雜訊／漂移／延遲；25% 的機器人整回合沒有地形輸入，光達失效時同一個策略仍可盲走。
#  3. 主網路前 125 維與舊策略 s4d 相同、新輸入權重從 0 開始，所以第 0 輪就等於舊策略。
import math, os
import numpy as np, torch, torch.nn as nn
import isaaclab.envs.mdp as mdp
from isaaclab.managers import EventTermCfg as EventTerm
import isaaclab.terrains as tg
from k1_env import K1Env, make_cfg, payload, stairs_up, stairs_steep, use_side, S
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP
F0, HE, HP, NH, NE, NZ, RW = 25, 10, 5, 117, 12, 32, .254      # 單幀維度、估測器幀數、主網路幀數、高度點、估測量、地形特徵、輪半徑


def terrains2(steep=False):
    st = lambda c, p, h, w=.30: c(proportion=p, step_height_range=h, step_width=w, platform_width=3., border_width=.5); sl = lambda c, p, a: c(proportion=p, slope_range=(0., a), platform_width=2., border_width=.25); up, dn = tg.MeshInvertedPyramidStairsTerrainCfg, tg.MeshPyramidStairsTerrainCfg
    T = dict(flat=tg.MeshPlaneTerrainCfg(proportion=.06), rnd=tg.HfRandomUniformTerrainCfg(proportion=.05, noise_range=(0., .08), noise_step=.01, border_width=.25), wave=tg.HfWaveTerrainCfg(proportion=.05, amplitude_range=(0., .20), num_waves=3, border_width=.25),
             su=sl(tg.HfInvertedPyramidSlopedTerrainCfg, .11, 1.), sd=sl(tg.HfPyramidSlopedTerrainCfg, .08, .80), box=tg.MeshRandomGridTerrainCfg(proportion=.07, grid_width=.45, grid_height_range=(.02, .15), platform_width=2.),
             rock=tg.HfDiscreteObstaclesTerrainCfg(proportion=.09, obstacle_height_mode="fixed", obstacle_width_range=(.25, .9), obstacle_height_range=(.03, .17), num_obstacles=45, platform_width=2., border_width=.25),
             rail=tg.MeshRailsTerrainCfg(proportion=.07, rail_thickness_range=(.06, .30), rail_height_range=(.02, .14), platform_width=2.5), up=st(up, .22, (.04, .20)), up2=st(up, .12, (.06, .17)), dn=st(dn, .08, (.03, .18)))
    T["up"].function, T["up2"].function = stairs_up, stairs_steep
    if steep:      # 上坡加量（.11→.19），從階梯和平地挪
        for k, v in dict(su=.19, up=.17, up2=.11, flat=.04, wave=.04).items(): T[k].proportion = v
    return S(size=(8., 8.), border_width=15., num_rows=10, num_cols=22, horizontal_scale=.1, vertical_scale=.005, slope_threshold=None, use_cache=False, curriculum=True, sub_terrains=T)


class grip_on(mdp.randomize_rigid_body_material):
    """只改指定關卡的抓地力。v2a 的教訓：上坡關卡的摩擦隨機到 0.12，多數機器人怎樣都爬不上去、又扣打滑分，
    策略就學會「看到陡坡便停下」（關掉地形輸入反而爬得上去）。上坡關卡的摩擦要在物理上爬得動。"""
    def __call__(s, env, env_ids, static_friction_range, dynamic_friction_range, restitution_range, num_buckets, asset_cfg, make_consistent=False, names=("su",)):
        g = env.scene["terrain"]; c = env.cfg.scene.terrain.terrain_generator; p = np.cumsum([v.proportion for v in c.sub_terrains.values()]); p = p / p[-1]; nm = list(c.sub_terrains)
        col = torch.tensor([nm[int(np.min(np.where(i / c.num_cols + .001 < p)[0]))] in names for i in range(c.num_cols)], device=g.terrain_types.device); ids = col[g.terrain_types].nonzero().flatten()
        print("抓地力另設：", names, len(ids), "台", static_friction_range, flush=True); super().__call__(env, ids, static_friction_range, dynamic_friction_range, restitution_range, num_buckets, asset_cfg, make_consistent)


def make_cfg2(n=4096, pay=12., steep=False):
    c = make_cfg(4, False, n); use_side(c, False); c.stage = 5; c.scene.terrain.terrain_generator = terrains2(steep); c.scene.terrain.max_init_terrain_level = 4; c.hist = HE; c.observation_space = F0 * HE + NH + 1; c.kff = (0, 1); payload(c, pay)
    c.events.mat.params["restitution_range"] = (0., .3); c.rew = dict(c.rew, slip=-.3); c.blind = .25; c.push = 1.
    c.steep = steep
    if steep: q = dict(c.events.mat.params, static_friction_range=(.9, 1.6), dynamic_friction_range=(.9, 1.5)); c.events.grip = EventTerm(func=grip_on, mode="startup", params=dict(q, names=("su",)))
    return c


class K1Env2(K1Env):
    def __init__(s, cfg, render_mode=None, **k):
        super().__init__(cfg, render_mode, **k); N, D = s.num_envs, s.device; s.see = (torch.rand(N, 1, device=D) >= getattr(cfg, "blind", .25)).float(); s.hoff = torch.zeros(N, 1, device=D); s.hbuf = torch.zeros(N, 4, NH, device=D); s.hdly = torch.randint(0, 4, (N,), device=D)
        s.climb = torch.tensor([n in ("up", "up2", "box", "rail", "rock") for n in s.names], device=D)
        s.easy = torch.tensor([n == "su" and getattr(cfg, "steep", False) for n in s.names], device=D)      # 陡坡上打滑難免，扣分減為 1/5
        gx = torch.linspace(-.6, .6, 13, device=D) + .3; gy = torch.linspace(-.4, .4, 9, device=D); s.gx, s.gy = gx.repeat(9), gy.repeat_interleave(13)
    def _wheel(s):      # 輪子前進速度與輪緣速度差（打滑）、離地高、接觸力（偏航座標）
        d = s.rb.data; y = d.heading_w.torch; c, n = torch.cos(y)[:, None], torch.sin(y)[:, None]; v = d.body_lin_vel_w.torch[:, s.WB]; vf = v[..., 0] * c + v[..., 1] * n; om = (d.body_ang_vel_w.torch[:, s.WB, :2] * torch.stack([-n, c], -1)).sum(-1); slip = vf - om * RW
        p = d.body_pos_w.torch[:, s.WB]; r = p - d.root_pos_w.torch[:, None]; lx, ly = r[..., 0] * c + r[..., 1] * n, -r[..., 0] * n + r[..., 1] * c; k = ((s.gx[None, None] - lx[..., None]) ** 2 + (s.gy[None, None] - ly[..., None]) ** 2).argmin(-1); gz = s.hs.data.ray_hits_w.torch[..., 2].nan_to_num(0.).clamp(-50, 50).gather(1, k); clr = (p[..., 2] - RW - gz).clamp(-.3, .5)
        F = s.cs.data.net_normal_forces_w.torch[:, s.CW]; return slip, clr, F[..., 0] * c + F[..., 1] * n, F[..., 2]
    def _get_observations(s):
        o = super()._get_observations(); d = s.rb.data; h = s._heights(); s.hbuf = torch.roll(s.hbuf, 1, 1); s.hbuf[:, 0] = h; new = s.episode_length_buf <= 1
        if new.any(): s.hbuf[new] = h[new][:, None]
        g = s.hbuf[torch.arange(s.num_envs, device=s.device), s.hdly]; g = (g + s.hoff + .04 * (torch.rand_like(g) - .5)) * 2 * s.see; slip, clr, fx, fz = s._wheel(); hh = d.root_pos_w.torch[:, 2:3] - d.body_pos_w.torch[:, s.WB, 2].mean(1, keepdim=True)
        o["height"] = torch.cat([g, s.see], 1); o["est"] = torch.cat([d.root_lin_vel_b.torch * 2, (hh - .45) * 5, clr * 8, slip.clamp(-3, 3), (fx / 200).clamp(-4, 4), (fz / 200).clamp(-4, 4)], 1); return o
    def _get_rewards(s):
        t = super()._get_rewards(); slip, clr, fx, fz = s._wheel(); x = (slip.abs().clamp(max=3) * ((fx.abs() + fz.abs()) > 5)).sum(1) * s.cfg.rew["slip"] * s.step_dt; x = torch.where(s.easy[s.terr], .2 * x, x); s.sums["slip"] += x; return t + x
    def _reset_idx(s, i):
        super()._reset_idx(i)
        if hasattr(s, "see"):
            i = torch.arange(s.num_envs, device=s.device) if i is None else torch.as_tensor(i, device=s.device, dtype=torch.long); n = len(i); s.see[i] = (torch.rand(n, 1, device=s.device) >= getattr(s.cfg, "blind", .25)).float(); s.hoff[i] = .06 * (torch.rand(n, 1, device=s.device) - .5); s.hdly[i] = torch.randint(0, 4, (n,), device=s.device)


class EstActor(MLPModel):
    """觀測群組 policy（250）＋height（118）；估測值只給主網路當輸入，不讓 PPO 梯度回傳"""
    def __init__(s, *a, **k): super().__init__(*a, **k); s.est = MLP(F0 * HE, NE, [256, 128], "elu"); s.hnet = MLP(NH + 1, NZ, [128, 64], "elu")
    def _get_latent_dim(s): return F0 * HP + NE + NZ
    def estimate(s, x): return s.est(x[:, :F0 * HE])
    def latent_of(s, x): return torch.cat([x[:, :F0 * HP], s.estimate(x).detach(), s.hnet(x[:, F0 * HE:])], 1)
    def get_latent(s, obs, masks=None, hidden_state=None): return s.latent_of(s.obs_normalizer(torch.cat([obs[g] for g in s.obs_groups], -1)))
    def as_onnx(s): return Export(s)
class Export(nn.Module):
    is_recurrent = False; input_names = ["obs"]; output_names = ["actions", "est"]
    def __init__(s, m): import copy; super().__init__(); s.m = copy.deepcopy(m); s.out = m.distribution.as_deterministic_output_module(); s.input_size = m.obs_dim
    def forward(s, x): x = s.m.obs_normalizer(x); return s.out(s.m.mlp(s.m.latent_of(x))), s.m.estimate(x)
    def get_dummy_inputs(s): return (torch.zeros(1, s.input_size),)


class EstPPO(PPO):
    def __init__(s, *a, **k): super().__init__(*a, **k); s.eopt = torch.optim.Adam(s._raw_actor.est.parameters(), lr=1e-3)
    def update(s):
        L, T = super().update(); O = s.storage.observations.flatten(0, 1); n = O.batch_size[0]; m = s._raw_actor; tot = 0; k = 0      # clear() 只歸零游標，資料還在
        for idx in torch.randperm(n, device=s.device).chunk(4):
            b = O[idx]; x = m.obs_normalizer(torch.cat([b[g] for g in m.obs_groups], -1)); loss = nn.functional.smooth_l1_loss(m.estimate(x), b["est"]); s.eopt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.est.parameters(), 1.); s.eopt.step(); tot += loss.item(); k += 1
        with torch.no_grad(): e = (m.estimate(x) - b["est"]).abs().mean(0); T.update({"Est/v_x": e[0].item() / 2, "Est/v_y": e[1].item() / 2, "Est/height": e[3].item() / 5, "Est/clear": e[4:6].mean().item() / 8, "Est/slip": e[6:8].mean().item()})
        s.eopt.zero_grad(set_to_none=True); L["est"] = tot / k; return L, T


# ---- 左右鏡射（沿用 sym.py 的單幀排列）
import sym as _s
_I, _G = _s.ACT[0][:F0], _s.ACT[1][:F0]; _H = [13 * (8 - r) + c for r in range(9) for c in range(13)]
PI, PS = [i + F0 * k for k in range(HE) for i in _I], list(_G) * HE; EI, ES = [0, 1, 2, 3, 5, 4, 7, 6, 9, 8, 11, 10], [1., -1., 1.] + [1.] * 9
def _m(x, i, g): return x[..., torch.tensor(i, device=x.device)] * torch.tensor(g, device=x.device, dtype=x.dtype)
def augment(env=None, obs=None, actions=None):
    if obs is not None: m = obs.clone(); m["policy"] = _m(obs["policy"], PI, PS); m["height"] = obs["height"][..., torch.tensor(_H + [NH], device=obs["height"].device)]; m["est"] = _m(obs["est"], EI, ES); m["critic"] = _s._m(obs["critic"], _s.CRI); obs = torch.cat([obs, m], 0)
    if actions is not None: actions = torch.cat([actions, _s.mirror_action(actions)], 0)
    return obs, actions


def warm(alg, path, std=.3):
    """載入舊策略（s4d，125 維）或第二代檢查點"""
    P = torch.load(path, weights_only=False, map_location=alg.device); A, C = P["actor_state_dict"], P["critic_state_dict"]; N = alg._raw_actor.state_dict(); old = "est.0.weight" not in A
    for n, v in A.items():
        if not old or v.shape == N[n].shape: N[n] = v.clone()
        elif n.startswith("obs_normalizer"): w = torch.zeros_like(N[n]) if "mean" in n else torch.full_like(N[n], .25 if "var" in n else .5); w[..., :F0 * HP] = v; w[..., F0 * HP:F0 * HE] = v[..., :F0].repeat(1, HE - HP) if v.dim() == 2 else v[:F0].repeat(HE - HP); w[..., -1:] = 0. if "mean" in n else 1.; N[n] = w
        else: w = torch.zeros_like(N[n]); w[:, :v.shape[1]] = v; N[n] = w; print("擴充", n, tuple(v.shape), "→", tuple(w.shape))
    for n in N:
        if n.endswith("count"): N[n] = torch.clamp(N[n], max=2 * 10 ** 7)
        if n == "distribution.std_param" and std > 0: N[n] = N[n].clamp(min=std)
    alg._raw_actor.load_state_dict(N); K = alg._raw_critic.state_dict()
    for n, v in C.items():
        if v.shape == K[n].shape: K[n] = v.clone()
        else: w = torch.ones_like(K[n]) if n.endswith(("_var", "_std")) else torch.zeros_like(K[n]); w[..., :min(v.shape[-1], w.shape[-1])] = v[..., :w.shape[-1]]; K[n] = w; print("critic 調整", n, tuple(v.shape), "→", tuple(w.shape))
    alg._raw_critic.load_state_dict(K); print("起點", path, "舊策略" if old else "第二代", flush=True)
