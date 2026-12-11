"""實機版原地跳: 3 cm → 5 cm → 10 cm 三個訓練階段 (使用者依序執行)。

扭力依據 (jump_torque_check / 實機版示範 jump_expert.REAL_KW, 2026-12-11):
  腿扭力上限 45 N·m 撐不住、50 不穩、55 可跳 3/5 cm、60 可跳 3/5/10 cm (10 cm 實測 8.0–12.5)
  → 訓練上限 = 能跳的最低值再加約 5 N·m 餘裕: 3 cm 60、5 cm 60、10 cm 65 N·m
  實機: RobStride 驅動器的扭力限制參數設成同一個值 (髖 / 膝 RS04)。

    python jump_stages.py --stage 3          # 示範 BC/DAgger → PPO (約 1.5 h)
    python jump_stages.py --stage 5          # 接 3 cm 的模型續訓 (約 1 h)
    python jump_stages.py --stage 10         # 接 5 cm 的模型續訓 (約 1.5 h)
    python jump_stages.py --stage 3 --dry    # 只印指令
    python jump_stages.py --chain 5 10 15 20 --wait 3
        # 等 3 cm 階段結束後依序自動跑; 每階段評估若「過載」(單輪力 20 ms > 1000 N、連桿力 > 2267 N、撞膝限位、跌倒) 就停,
        # 最後沒過載的階段 = 能跳的最高高度; 總表 runs/capacity/jump_chain.md
15 / 20 cm 為探索極限的階段 (扭力上限 75 / 90 N·m, 仍在 80 % = 96 以內)。
每階段訓練完自動跑承受能力評估 (capacity_eval.py, 用同一個扭力上限), 訓練過程影片在 runs/<名稱>/videos/。
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

STAGES = {
    3: dict(name="exp_jump_3cm", cap=60, h=(0.02, 0.04), steps="5e6", src=None),
    5: dict(name="exp_jump_5cm", cap=60, h=(0.02, 0.06), steps="4e6", src="exp_jump_3cm"),
    10: dict(name="exp_jump_10cm", cap=65, h=(0.03, 0.10), steps="5e6", src="exp_jump_5cm"),
    15: dict(name="exp_jump_15cm", cap=75, h=(0.03, 0.15), steps="5e6", src="exp_jump_10cm", brg="GE10C"),
    20: dict(name="exp_jump_20cm", cap=90, h=(0.03, 0.20), steps="5e6", src="exp_jump_15cm", brg="GE10C"),
    # 25 cm (使用者 2026-12-11: 看看能不能做到): 扭力用到上限 80 % 峰值 96 N·m; 理想 27–32 cm, 預估實際 15–20 cm → 挑戰
    25: dict(name="exp_jump_25cm", cap=96, h=(0.03, 0.25), steps="6e6", src="exp_jump_20cm", brg="GE10C"),
}
# 硬體變更後可覆寫各階段腿扭力上限: runs/stage_caps.json {"3": 60, "5": 60, ...} (retrain_all.py --auto-caps 會依扭力確認產生)
_CAPS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "stage_caps.json")
if os.path.exists(_CAPS):
    import json as _json
    for _k, _v in _json.load(open(_CAPS, encoding="utf-8")).items():
        if not _k.startswith("_") and int(_k) in STAGES:
            STAGES[int(_k)]["cap"] = int(_v)
EVAL_H = {3: ["0.02", "0.03", "0.04"], 5: ["0.03", "0.05", "0.06"], 10: ["0.03", "0.05", "0.08", "0.10"],
          15: ["0.05", "0.10", "0.12", "0.15"], 20: ["0.05", "0.10", "0.15", "0.20"],
          25: ["0.05", "0.15", "0.20", "0.25"]}
# 過載判定 (數值都在 hw.py): 輪 20 ms 平均峰值 > hw.WHEEL_FN_PEAK、連桿 > 該階段軸承的過載線、撞機械限位、跌倒 → 停;
# 連桿 > 注意線只標 △。各階段用的連桿軸承寫在 STAGES 的 brg (沒寫 = hw.LINK_BEARING_LEGACY)
import hw  # noqa: E402
LIM_FN20, LIM_HIT = hw.WHEEL_FN_PEAK, 5.0
BRG = hw.BEARINGS


def brg(k):
    return BRG[STAGES[k].get("brg", hw.LINK_BEARING_LEGACY)]


def cmds(k):
    s = STAGES[k]
    n, cap, (h0, h1) = s["name"], str(s["cap"]), s["h"]
    common = ["--task", "jump", "--real", "--tq-cap", cap, "--h-range", str(h0), str(h1)]
    out = []
    if s["src"] is None:
        out.append(["bc_pretrain.py", "--task", "jump", "--real", "--tq-cap", cap, "--h-range", str(h0), str(h1),
                    "--name", n, "--iters", "8", "--steps", "50000"])
        out.append(["train.py", *common, "--name", n, "--init", f"runs/{n}/model_bc.zip",
                    "--steps", s["steps"], "--envs", "32", "--workers", "8"])
    else:
        src = f"runs/{s['src']}/model_last.zip"
        if "brg" in s:
            common += ["--bearing", s["brg"]]
        out.append(["train.py", *common, "--name", n, "--resume", src, "--leg-std", "0.15",
                    "--steps", s["steps"], "--envs", "32", "--workers", "8"])
    out.append(["capacity_eval.py", "--ctrl", f"runs/{n}/model_last.zip", "--tag", n, "--heights", *EVAL_H[k]])
    return out


def check(k):
    """讀該階段的承受能力評估 → (過載?, 摘要 dict)"""
    import json
    import numpy as np
    s = STAGES[k]
    rows = json.load(open(os.path.join(HERE, "runs", "capacity", s["name"] + ".json"), encoding="utf-8"))
    ph = [r[p] for r in rows for p in ("起跳", "落地") if p in r]
    top = max(r["h"] for r in rows)
    sm = dict(stage=k, name=s["name"], cap=s["cap"], top=top,
              apex_top=float(np.mean([r["c_max"] for r in rows if r["h"] == top])),
              apex_top_min=float(min(r["c_max"] for r in rows if r["h"] == top)),
              apex=[(h, float(np.mean([r["c_max"] for r in rows if r["h"] == h]))) for h in sorted({r["h"] for r in rows})],
              fell=sum(r["fell"] for r in rows), n=len(rows),
              fn20=max(p["fn20"] for p in ph), fn_raw=max(p["fn_raw"] for p in ph), coupler=max(p["coupler"] for p in ph),
              hit=max(p["limit_hit"] for p in ph), i_leg=max(p["i_leg"] for p in ph), tau=max(max(p["tau_hip"], p["tau_knee"]) for p in ph))
    why = []
    if sm["fn20"] > LIM_FN20:
        why.append(f"單輪力 {sm['fn20']:.0f} N > {LIM_FN20:.0f}")
    b = brg(k)
    sm["brg"] = STAGES[k].get("brg", hw.LINK_BEARING_LEGACY)
    if sm["coupler"] > b["lim"]:
        why.append(f"連桿力 {sm['coupler']:.0f} N > {b['lim']:.0f}")
    if sm["hit"] > LIM_HIT:
        why.append(f"撞膝限位 {sm['hit']:.0f} N·m")
    if sm["fell"]:
        why.append(f"跌倒 {sm['fell']}/{sm['n']}")
    sm["over"] = why
    sm["warn"] = [f"連桿 {sm['coupler']:.0f} N > {b['warn']:.0f}"] if b["warn"] < sm["coupler"] <= b["lim"] else []
    return bool(why), sm


def write_summary(sums):
    md = ["# 原地跳逐級加高 — 能跳多高不過載\n",
          f"過載判定: 單輪力 20 ms > {LIM_FN20:.0f} N、連桿力 > 過載線、撞膝限位、跌倒 (任一即停); 連桿 > 注意線 標 △\n",
          "".join(f"- 連桿軸承 {n}: 注意 {v['warn']:.0f} N / 過載 {v['lim']:.0f} N ({v['txt']})\n" for n, v in BRG.items()
            if n in {STAGES[m['stage']].get('brg', hw.LINK_BEARING_LEGACY) for m in sums}),
          "| 階段 | 腿扭力上限 | 連桿軸承 | 各目標 → 實際 (cm) | 最高目標達成 (最低) | 單輪力 20ms / 2ms | 連桿力 | 每腿電流 | 判定 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for m in sums:
        ap_ = ", ".join(f"{h*100:.0f}→{c*100:.1f}" for h, c in m["apex"])
        md.append(f"| {m['stage']} cm | {m['cap']} N·m | {m.get('brg', 'HK1012')} | {ap_} | {m['apex_top']*100:.1f} ({m['apex_top_min']*100:.1f}) | "
                  f"{m['fn20']:.0f} / {m['fn_raw']:.0f} N | {m['coupler']:.0f} N | {m['i_leg']:.0f} A | "
                  f"{'✗ ' + '、'.join(m['over']) if m['over'] else ('△ ' + '、'.join(m['warn']) if m.get('warn') else '✓ 未過載')} |")
    ok = [m for m in sums if not m["over"]]
    if ok:
        b = max(ok, key=lambda m: m["apex_top"])
        md.append(f"\n**目前不過載的最高: {b['apex_top']*100:.1f} cm (階段 {b['stage']} cm, 腿扭力上限 {b['cap']} N·m)**")
    open(os.path.join(HERE, "runs", "capacity", "jump_chain.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


def run_stage(k, dry=False):
    s = STAGES[k]
    if s["src"] and not dry and not os.path.exists(os.path.join(HERE, "runs", s["src"], "model_last.zip")):
        sys.exit(f"先跑上一階段: runs/{s['src']}/model_last.zip 不存在")
    os.makedirs(os.path.join(HERE, "runs", s["name"]), exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    for c in cmds(k):
        print(">>", "python", " ".join(c), flush=True)
        if dry:
            continue
        log = os.path.join(HERE, "runs", s["name"], os.path.splitext(c[0])[0] + ".log")
        with open(log, "w", encoding="utf-8") as f:
            p = subprocess.Popen([PY, "-u", os.path.join(HERE, c[0]), *c[1:]], cwd=HERE, env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
            for line in p.stdout:                      # 同時印到畫面 + 寫 log
                print(line, end="", flush=True)
                f.write(line)
                f.flush()                              # 控制台 / 影片程式即時讀得到
            if p.wait() != 0:
                sys.exit(f"失敗: {c[0]} (log: {log})")
    print(f"\n階段 {k} cm 完成 → runs/{s['name']}/  (評估 runs/capacity/{s['name']}.md, 影片 runs/{s['name']}/videos/)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=sorted(STAGES))
    ap.add_argument("--chain", type=int, nargs="+", choices=sorted(STAGES), help="依序自動跑這些階段, 過載就停")
    ap.add_argument("--wait", type=int, choices=sorted(STAGES), help="先等這個階段 (別的程式在跑) 的評估結果出來")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--summary", type=int, nargs="+", choices=sorted(STAGES), help="只用現有評估結果重產總表")
    ap.add_argument("--after-log", default=None, help="先等另一個串接的 log 出現「全部階段完成」(過載停止就不跑) 再開始 --chain")
    a = ap.parse_args()
    if a.summary:
        write_summary([check(k)[1] for k in a.summary])
        return
    if a.stage:
        run_stage(a.stage, a.dry)
        return
    import time
    sums = []
    pending = os.path.join(HERE, "runs", "chain_pending")             # 有它 = 串接還沒結束 (showcase 監看不要退出)
    if a.chain and not a.dry:
        open(pending, "w").write(" ".join(map(str, a.chain)))
    try:
        _chain(a, sums, time)
    finally:
        if os.path.exists(pending):
            os.remove(pending)


def _chain(a, sums, time):
    if a.after_log:
        print(f"等 {a.after_log} 的串接結束 ...", flush=True)
        while True:
            t = open(a.after_log, encoding="utf-8", errors="ignore").read()[-3000:] if os.path.exists(a.after_log) else ""
            if "全部階段完成" in t:
                break
            if "→ 停止" in t or "失敗:" in t:
                print("前一個串接過載停止 / 失敗 → 不往上加", flush=True)
                return
            time.sleep(60)
    if a.chain and not a.wait:                                        # 總表接上前面已完成的階段
        sums += [check(k)[1] for k in sorted(STAGES) if k < min(a.chain)
                 and os.path.exists(os.path.join(HERE, "runs", "capacity", STAGES[k]["name"] + ".json"))]
    if a.wait:
        res = os.path.join(HERE, "runs", "capacity", STAGES[a.wait]["name"] + ".json")
        print(f"等階段 {a.wait} cm 的評估結果 ({res}) ...", flush=True)
        while not os.path.exists(res):
            time.sleep(60)
        time.sleep(30)                                   # 等評估檔寫完
        over, sm = check(a.wait)
        sums.append(sm)
        write_summary(sums)
        if over:
            print(f"階段 {a.wait} cm 已過載, 停止", flush=True)
            return
    for k in a.chain or []:
        run_stage(k, a.dry)
        if a.dry:
            continue
        over, sm = check(k)
        sums.append(sm)
        write_summary(sums)
        if over:
            print(f"\n階段 {k} cm 過載 ({'、'.join(sm['over'])}) → 停止; 上一階段是不過載的最高", flush=True)
            return
    print("\n全部階段完成", flush=True)


if __name__ == "__main__":
    main()
