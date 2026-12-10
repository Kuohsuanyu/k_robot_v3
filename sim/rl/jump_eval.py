"""跳躍 / 台階固定條件評估 (確定性策略, 不加推力, 與訓練用的隨機抽樣分開)。

    python jump_eval.py --ctrls jump_expert runs/rl_v2_jump/model_bc.zip runs/rl_v2_jump/model_last.zip \
                        --names 示範 BC rl_v2 --tag v2

平地: 目標 3 / 6 / 9 / 12 cm × 原地 / 0.5 m/s × N 次 (1.5 s 時下指令, 跑 4 s)
台階: 1–4 階、高 3–10 cm、0.8–1.0 m/s 開過去 (與訓練同分布, 含參數隨機化), N 個種子
記錄: 有沒有跳起來、頂點誤差、跌倒、單輪法向力峰值 (20 ms 平均, 上限 1000 N)、台階成功率
輸出 runs/jump_eval/<tag>.json / .md
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

import biped_env as be

HERE = os.path.dirname(os.path.abspath(__file__))
HEIGHTS = [0.03, 0.06, 0.09, 0.12]
VXS = [0.0, 0.5]


def _ctrl(spec, env):
    if spec == "jump_expert":
        from jump_expert import JumpExpert
        ex = JumpExpert(env)

        class C:
            def reset(self, env):
                ex.reset()

            def act(self, obs):
                return ex.act(obs)
        return C()
    import bench
    return bench._make_ctrl(spec)


def one(job):
    import jump_env as je
    spec, kind, h, vx, seed = job
    if kind == "flat":
        env = je.JumpEnv(seed=seed, stairs=0.0, push=False, randomize=False)
        t_j = 75
        env.trigger_fn = lambda e: h if e.t == t_j else None
        secs = 4.0
    else:
        env = je.JumpEnv(seed=seed, stairs=1.0, push=False, randomize=True)
        secs = 8.0
    ctrl = _ctrl(spec, env)
    obs, _ = env.reset(seed=seed)
    ctrl.reset(env)
    if kind == "flat":
        env.fixed_cmd, env.cmd = (vx, 0.0), np.array([vx, 0.0])
    else:
        top = env.risers[-1][1] if env.risers else 0.0
        n_st, riser = len(env.risers), (env.risers[0][2] if env.risers else 0.0)
    fell, fnpk, zmax, t_reach, t_fall = False, 0.0, 0.0, None, None
    for k in range(int(secs * 50)):
        obs, r, term, trunc, info = env.step(ctrl.act(obs))
        if k >= 10:                                        # 開頭 0.2 s 落地沉降不算
            fnpk = max(fnpk, float(info["wheel_fn"].max()))
        if kind == "stairs":                               # 兩輪都站上的最高高度 (最後一階之後會開下平台, 所以記最高)
            wz = min(float(env.d.xpos[b][2]) for b in env.wheel_body) - env.r_wheel
            zmax = max(zmax, wz)
            if t_reach is None and wz > top - 0.02:
                t_reach = k
        if term:
            fell, t_fall = True, k
            break
    out = dict(spec=spec, kind=kind, h=h, vx=vx, seed=seed, fell=fell, fn_peak=fnpk)
    if kind == "flat":
        js = env.jump_log
        j = js[0] if js else dict(flew=False, c_max=0.0)
        out.update(flew=bool(j["flew"]), c_max=float(j["c_max"]), err=abs(float(j["c_max"]) - h) if j["flew"] else None)
    else:
        # 成功 = 兩輪都站上最上階, 而且之後 1 s 內沒跌倒 (開下平台尾端後跌倒不算台階失敗)
        ok = t_reach is not None and (t_fall is None or t_fall > t_reach + 50)
        cleared = int(np.clip(np.floor((zmax + 0.02) / max(riser, 1e-3)), 0, n_st))
        out.update(n_steps=n_st, top=top, riser=riser, ok=ok, cleared=cleared,
                   fell_on=bool(fell and not ok))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctrls", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=3, help="平地每格次數")
    ap.add_argument("--stairs", type=int, default=30, help="台階種子數")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--tag", default="dev")
    a = ap.parse_args()
    jobs = []
    for spec in a.ctrls:
        jobs += [(spec, "flat", h, vx, s) for h in HEIGHTS for vx in VXS for s in range(a.n)]
        jobs += [(spec, "stairs", None, None, 100 + s) for s in range(a.stairs)]
    with Pool(a.procs) as p:
        res = p.map(one, jobs, chunksize=1)

    lines = [f"# 跳躍 / 台階評估 ({a.tag})", "",
             "確定性策略、無推力。平地: 1.5 s 下指令; 台階: 與訓練同分布 (1–4 階、3–10 cm、0.8–1.0 m/s、含參數隨機化)。",
             f"輪力 = 單輪法向力 20 ms 平均的峰值 (開頭 0.2 s 不算), 上限 {be.WHEEL_FN_PEAK:.0f} N。", "",
             "| 控制器 | 目標 | 原地: 頂點 (cm) / 跌倒 / 輪力峰值 (N) | 0.5 m/s: 頂點 / 跌倒 / 輪力峰值 |", "|---|---|---|---|"]
    summ = {}
    for spec, name in zip(a.ctrls, a.names):
        R = [r for r in res if r["spec"] == spec]
        s = summ[name] = dict(flat={}, stairs={})
        for h in HEIGHTS:
            cells = []
            for vx in VXS:
                rr = [r for r in R if r["kind"] == "flat" and r["h"] == h and r["vx"] == vx]
                fl = [r for r in rr if r["flew"]]
                c = np.mean([r["c_max"] for r in fl]) * 100 if fl else float("nan")
                f = sum(r["fell"] for r in rr)
                fn = max(r["fn_peak"] for r in rr)
                s["flat"][f"{h*100:.0f}cm_vx{vx}"] = dict(c_max_cm=c, flew=len(fl), n=len(rr), fell=f, fn_peak=fn)
                warn = " ⚠️" if fn > be.WHEEL_FN_PEAK else ""
                cells.append(f"{c:.1f} ({len(fl)}/{len(rr)} 跳起) / {f} / {fn:.0f}{warn}")
            lines.append(f"| {name} | {h*100:.0f} cm | {cells[0]} | {cells[1]} |")
        st = [r for r in R if r["kind"] == "stairs"]
        s["stairs"] = dict(ok=sum(r["ok"] for r in st), n=len(st), fell=sum(r["fell"] for r in st),
                           fn_peak_p50=float(np.median([r["fn_peak"] for r in st])),
                           fn_over=sum(r["fn_peak"] > be.WHEEL_FN_PEAK for r in st),
                           by_riser={})
        for lo, hi in ((0.03, 0.055), (0.055, 0.08), (0.08, 0.101)):
            g = [r for r in st if lo <= r["riser"] < hi]
            s["stairs"]["by_riser"][f"{lo*100:.1f}-{hi*100:.1f}cm"] = f"{sum(r['ok'] for r in g)}/{len(g)}"
        s["stairs"]["steps_cleared"] = f"{sum(r['cleared'] for r in st)}/{sum(r['n_steps'] for r in st)}"
        s["stairs"]["fell"] = sum(r["fell_on"] for r in st)
    lines += ["", "台階成功 = 兩輪都站上最上階且之後 1 s 沒跌倒; 階數 = 全部回合上去的階數 / 總階數; 跌倒 = 沒成功且跌倒。", "",
              "| 控制器 | 台階成功 | 上去的階數 | 跌倒 | 依階高 (成功/次數) | 輪力峰值中位數 | 輪力 > 1000 N 次數 |",
              "|---|---|---|---|---|---|---|"]
    for name in a.names:
        t = summ[name]["stairs"]
        br = ", ".join(f"{k}: {v}" for k, v in t["by_riser"].items())
        lines.append(f"| {name} | {t['ok']}/{t['n']} | {t['steps_cleared']} | {t['fell']} | {br} | {t['fn_peak_p50']:.0f} N | {t['fn_over']} |")
    od = os.path.join(HERE, "runs", "jump_eval")
    os.makedirs(od, exist_ok=True)
    json.dump(dict(summary=summ, raw=res), open(os.path.join(od, a.tag + ".json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, default=float)
    open(os.path.join(od, a.tag + ".md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
