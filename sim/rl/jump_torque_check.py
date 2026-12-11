"""確認原地跳 3 / 5 / 10 cm 各要多少腿扭力: 用跳躍示範控制器 (jump_expert, 閉環蹬到目標起跳速度) 在不同「腿扭力硬上限」下跳,
看跳不跳得到、落地站不站得住、峰值 (輪力 / 連桿力 / 每腿電流) 多大 → 決定每個訓練階段的 tq_cap。

    python jump_torque_check.py                      # 預設 上限 45–80 × 高度 3/5/10 cm × 3 種子 × 名目/隨機化 (實機版示範)
    python jump_torque_check.py 55,60,65             # 指定上限
輸出 runs/capacity/torque_check.md / .json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import capacity_eval as ce   # noqa: E402

CAPS = [45, 50, 55, 60, 70, 80]
from jump_expert import REAL_KW   # noqa: E402  實機版示範 (蹲淺、蹲慢、頂點放開收腿)
HS = [0.03, 0.05, 0.10]


def main():
    caps = [float(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else CAPS
    rows = []
    for cap in caps:
        for h in HS:
            for seed in range(3):
                for rnd in (False, True):
                    r = ce.jump_once("jump_expert", h, seed, rnd, env_kw=dict(real=True, tq_cap=cap), expert_kw=REAL_KW)
                    r["cap"] = cap
                    rows.append(r)
            g = [r for r in rows if r["cap"] == cap and r["h"] == h]
            print(f"上限 {cap:3.0f} N·m  目標 {h*100:4.0f} cm → 頂點 {np.mean([r['c_max'] for r in g])*100:5.1f} "
                  f"(最低 {min(r['c_max'] for r in g)*100:4.1f})  跌倒 {sum(r['fell'] for r in g)}/{len(g)}  "
                  f"落地輪力 20ms {max(r.get('落地', {}).get('fn20', 0) for r in g):4.0f} N  "
                  f"連桿 {max(max(r.get(p, {}).get('coupler', 0) for p in ('起跳', '落地')) for r in g):5.0f} N  "
                  f"每腿電流 {max(max(r.get(p, {}).get('i_leg', 0) for p in ('起跳', '落地')) for r in g):4.0f} A  "
                  f"膝最深 {min(r['knee_min'] for r in g):6.1f}°", flush=True)
    out = os.path.join(HERE, "runs", "capacity")
    os.makedirs(out, exist_ok=True)
    json.dump(rows, open(os.path.join(out, "torque_check.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    md = ["# 原地跳扭力確認 (jump_expert, 腿扭力硬上限)\n",
          "每格 6 次 (3 種子 × 名目 / 隨機化) — 頂點平均 (最低)、跌倒、峰值取最大\n",
          "| 腿扭力上限 | 目標 | 頂點 cm | 跌倒 | 起跳輪力 20ms | 落地輪力 20ms | 落地輪力 2ms | 連桿力 | 每腿電流 | 膝最深 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for cap in caps:
        for h in HS:
            g = [r for r in rows if r["cap"] == cap and r["h"] == h]
            mx = lambda p, k: max(r.get(p, {}).get(k, 0) for r in g)   # noqa: E731
            md.append(f"| {cap:.0f} N·m | {h*100:.0f} cm | {np.mean([r['c_max'] for r in g])*100:.1f} "
                      f"({min(r['c_max'] for r in g)*100:.1f}) | {sum(r['fell'] for r in g)}/{len(g)} | "
                      f"{mx('起跳', 'fn20'):.0f} | {mx('落地', 'fn20'):.0f} | {mx('落地', 'fn_raw'):.0f} | "
                      f"{max(mx('起跳', 'coupler'), mx('落地', 'coupler')):.0f} | "
                      f"{max(mx('起跳', 'i_leg'), mx('落地', 'i_leg')):.0f} A | {min(r['knee_min'] for r in g):.0f}° |")
    open(os.path.join(out, "torque_check.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
