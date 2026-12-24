# 抽查 PhysX 環境：零動作站姿＋簡單平衡，檢查質量、接觸力、輪高、地形掃描
import os, sys; os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"; os.environ["GIT_PYTHON_REFRESH"] = "quiet"; sys.stdout.reconfigure(encoding="utf-8")
import torch
from k1_env import *
for_stage = int(sys.argv[1]) if len(sys.argv) > 1 else 1
c = make_cfg(for_stage, False, 64); c.events = None; e = K1Env(c); e.reset(); e.play = True; e.cmd[:] = 0; e.cmd[:, 2] = .44; d = e.rb.data; z = torch.zeros(64, 6, device=e.device)
print("質量", d.body_mass.torch[0].sum().item(), "剛體", e.rb.body_names); print("關節限制", d.joint_pos_limits.torch[0][e.J].cpu().numpy().round(3).tolist())
F = []; H = []; Z = []
for k in range(60):
    p = d.projected_gravity_b.torch[:, 0]; w = d.root_ang_vel_b.torch[:, 1]; vx = d.root_lin_vel_b.torch[:, 0]; a = z.clone(); u = 30 * torch.asin(p.clamp(-1, 1)) + 3 * w + .5 * vx      # p>0 表示往前傾
    a[:, 2] = a[:, 5] = (u / 10 + vx / .254 / 10 * .9); o, r, t, x, _ = e.step(a); Fw = e.cs.data.net_normal_forces_w.torch[:, e.CW]; ok = d.projected_gravity_b.torch[:, 2] < -.95
    if k > 25 and ok.any(): F.append(Fw[ok].sum(1)[:, 2].mean().item()); Z.append((d.body_pos_w.torch[ok][:, e.WB, 2].mean() - e.tr.env_origins[ok][:, 2].mean()).item()); hs = e._heights()[ok]; H.append((hs.mean().item(), hs.min().item(), hs.max().item()))
import numpy as np; print("直立比例", ok.float().mean().item(), "兩輪支撐力合計 %.1f N（應約 298）" % np.mean(F), "輪心離地 %.3f m（應 0.254）" % np.mean(Z), "掃描高度 平均/最小/最大", np.mean(H, 0).round(3)); os._exit(0)
