# Isaac Lab 端評估：各地形 × 難度 × 載重，不開前饋、用平均動作。（Isaac Lab 環境） python isaac_levels.py <pt> [環境數]
# 成功＝20 秒內離開地形中心 4 m 且沒跌倒（和訓練的升級條件相同）
import os, sys, json
os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"; os.environ["GIT_PYTHON_REFRESH"] = "quiet"; sys.stdout.reconfigure(encoding="utf-8", errors="replace"); H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "train"))
import torch
from k1_env import *
N = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
c = make_cfg(4, False, N); payload(c, 12.); c.kff = (0, 1); c.push = 0.; c.seed = 7; use_side(c, torch.load(sys.argv[1], map_location='cpu', weights_only=False)['actor_state_dict']['mlp.0.weight'].shape[1] == 126); e = K1Env(c); D = e.device
S = torch.load(sys.argv[1], map_location=D, weights_only=False)["actor_state_dict"]; mu, sd = S["obs_normalizer._mean"], S["obs_normalizer._std"]; L = sorted({int(k.split(".")[1]) for k in S if k.startswith("mlp.")})
def pi(o):
    x = (o - mu) / (sd + 1e-2)
    for i, k in enumerate(L): x = x @ S["mlp.%d.weight" % k].T + S["mlp.%d.bias" % k]; x = torch.nn.functional.elu(x) if i < len(L) - 1 else x
    return x
with torch.inference_mode():
    e.reset(); e.common_step_counter = 10; e.tr.terrain_levels[:] = torch.randint(0, 10, (N,), device=D); e.tr.env_origins[:] = e.tr.terrain_origins[e.tr.terrain_levels, e.tr.terrain_types]
    lv = e.tr.terrain_levels.clone(); e.common_step_counter = 0; e.reset(); o = e._get_observations()["policy"]; e.episode_length_buf[:] = 0; ter = e.terr.clone(); m = e.rb.data.body_mass.torch[:, e.B["base_link"]]; dm = m - 13.
    ok = torch.zeros(N, dtype=torch.bool, device=D); dead = ok.clone(); st = e.dist0.clone()
    for t in range(985):
        ob, _, term, to, _ = e.step(pi(o).clamp(-8, 8)); o = ob["policy"]; far = (e.rb.data.root_pos_w.torch[:, :2] - st).norm(dim=1) > 4.; done = term | to; ok |= far & ~dead & ~done; dead |= done
    R = {}
    for k, nm in enumerate(e.names):
        for tag, q in (("空載", dm.abs() <= 2), ("+2～7 kg", (dm > 2) & (dm <= 7)), ("+7～12 kg", dm > 7)):
            R[nm + "｜" + tag] = ["%2.0f%%(%d)" % (100 * ok[s].float().mean(), int(s.sum())) if (s := (ter == k) & q & (lv >= a) & (lv < a + 2)).any() else "—" for a in range(0, 10, 2)]
    print("地形｜載重：難度 0-1、2-3、4-5、6-7、8-9 的成功率（台數）")
    for k, v in R.items(): print("  %-16s %s" % (k, "  ".join(v)), flush=True)
json.dump(R, open(os.path.join(H, "..", "results", "isaac_levels.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("DONE", flush=True); os._exit(0)
