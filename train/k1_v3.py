# K1 第三代訓練：網路和觀測與第二代完全相同（k1_v2.py），只改「練什麼」
#  1. 遙控搶斷：35% 的機器人在任何地形上都收到像遙控器的指令（急停、倒退、轉向，0.6～4 秒就換一次）。
#     第二代在坡和階梯上只練過「保持航向往前」，人一接手就是沒練過的情況。
#  2. 難度上限收到做得到的範圍：踏面至少要 sqrt(2Rh−h²)（R=254 mm、h=17 cm 時 24 cm），以前的 45° 樓梯輪子上不去，
#     只會讓策略學到「不要動」（v2b 第 100 輪後跌倒率 7%→30%，之後越練越保守）。
#  3. 有前進指令卻停住超過 1 秒要扣分；沒有速度指令時要真的停住（包含坡上）。
import torch
import isaaclab.terrains as tg
from isaaclab.envs.mdp import randomize_rigid_body_material      # noqa: F401（k1_v2 的 grip_on 需要）
from k1_v2 import K1Env2, make_cfg2


def stairs_ok(difficulty, cfg):      # 階高 6→17 cm、踏面 40→27 cm（9°→32°）
    from isaaclab.terrains.trimesh.mesh_terrains import inverted_pyramid_stairs_terrain as g
    c = cfg.copy(); c.step_width = .40 - .13 * difficulty; return g(difficulty, c)


def make_cfg3(n=4096, pay=12., rc=.35, push=.6, hold=-1.5):
    c = make_cfg2(n, pay, True); T = c.scene.terrain.terrain_generator.sub_terrains
    T["up2"].function = stairs_ok; T["up"].step_height_range = (.04, .18); T["su"].slope_range = (0., .90)
    c.rew = dict(c.rew, stall=-3., hold=hold); c.rc = rc; c.push = push; return c


class K1Env3(K1Env2):
    def __init__(s, cfg, render_mode=None, **k):
        super().__init__(cfg, render_mode, **k); s.rc = torch.rand(s.num_envs, device=s.device) < cfg.rc; s.stl = torch.zeros(s.num_envs, device=s.device)
    def _sample(s, i):
        super()._sample(i)
        if not hasattr(s, "rc"): return
        j = i[s.rc[i]]; n = len(j)
        if not n: return
        u = lambda a, b: torch.rand(n, device=s.device) * (b - a) + a; g = s.useh[j]; r = u(0., 1.)
        v = torch.where(g, u(-.5, 1.), u(-1., 1.)); v = torch.where(r < .25, 0. * v, v); w = torch.where(u(0., 1.) < .5, u(-1., 1.), 0. * v)
        s.cmd[j, 0] = v; s.wfree[j] = w; s.useh[j] = False; s.tmr[j] = u(.6, 4.)
    def _commands(s):
        super()._commands(); s.cmdint[s.rc] = 0.      # 遙控情境走得近不算失敗，不降級
    def _get_rewards(s):
        t = super()._get_rewards(); d = s.rb.data; y = torch.where(s.useh, s.head, d.heading_w.torch); vf = (d.root_lin_vel_w.torch[:, :2] * torch.stack([torch.cos(y), torch.sin(y)], 1)).sum(1); c = s.cmd[:, 0]
        s.stl = torch.where((c.abs() > .25) & (vf * c.sign() < .08), s.stl + s.step_dt, (s.stl - 2 * s.step_dt).clamp(min=0)).clamp(max=2.)
        for k, x in (("stall", (s.stl > 1.).float()), ("hold", (c == 0).float() * (vf.abs() + .3 * (vf.abs() > .06)).clamp(max=1.))): x = x * s.cfg.rew[k] * s.step_dt; s.sums[k] += x; t = t + x
        return t
    def _reset_idx(s, i):
        if hasattr(s, "rc"):
            j = torch.arange(s.num_envs, device=s.device) if i is None else torch.as_tensor(i, device=s.device, dtype=torch.long); s.stl[j] = 0.; s.rc[j] = torch.rand(len(j), device=s.device) < s.cfg.rc
        super()._reset_idx(i)
