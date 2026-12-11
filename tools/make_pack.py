"""打包「連桿結構分析 + RL 訓練」交接資料夾 (給 FEA 軟體 / 有顯卡的電腦)。

    python tools/make_pack.py              # → 工作資料/biped_wheel_v1_pack_<日期>/ + 同名 .zip
    python tools/make_pack.py --no-zip

可重跑: 串接訓練 (jump_stages.py) 練出新階段後再跑一次, 會整包重建 (模型 / 評估 / 影片換成最新)。
資料夾名用英文 (Isaac Lab / 部分 FEA 軟體不吃中文路徑), 說明文件用中文。
"""
import argparse
import csv
import datetime
import glob
import json
import math
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # 雙足輪式_v1
RL = os.path.join(ROOT, "sim", "rl")
CAD = os.path.join(ROOT, "cad", "v1")
sys.path.insert(0, CAD)


def cp(src, dst):
    if not os.path.exists(src):
        print("  (缺)", os.path.relpath(src, ROOT))
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    (shutil.copytree if os.path.isdir(src) else shutil.copy2)(src, dst)
    return True


# ------------------------------------------------------------------ 01 FEA
FEA_STEP = ["coupler_x2", "crank_L_x1", "crank_R_x1", "pin_A_D10x21_x2", "pin_B_D10x25_x2", "shank_L_x1", "shank_R_x1",
            "thigh_L_x1", "thigh_R_x1", "knee_shaft_x2", "knee_sleeve_26x20x18.5_x2", "knee_yoke_L_x1", "knee_yoke_R_x1",
            "shim_14x10x1.25_x2", "rs03_mount_ring_x2", "biped_wheel_assembly_ref"]


def load_cases(out):
    import kin
    from params import R_CRANK
    rows = []
    for d in (200, 250, 300, 334, 400, 450, 500):
        s = kin.solve(d=d)
        knee_rel = s["th_s"] - s["th_t"]                       # 膝相對角 (模擬 knee 關節角)
        ux, uz = (s["B"][0] - s["A"][0]) / 320.0, (s["B"][1] - s["A"][1]) / 320.0   # 連桿 A→B 單位向量 (= 大腿方向)
        for tau in (60.0, 75.0, 96.0):
            f = kin.coupler_force(tau, s)
            rows.append(dict(d_hip_to_wheel_mm=d, knee_rel_deg=round(knee_rel, 1), phi_deg=round(s["phi"], 1),
                             thigh_deg=round(s["th_t"], 1), shank_deg=round(s["th_s"], 1),
                             tau_knee_Nm=tau, coupler_force_N=round(f),
                             coupler_dir_x=round(ux, 4), coupler_dir_z=round(uz, 4),
                             crank_tangential_N=round(tau / (R_CRANK / 1000.0)),
                             A_x=round(s["A"][0], 1), A_z=round(s["A"][1], 1), B_x=round(s["B"][0], 1), B_z=round(s["B"][1], 1),
                             K_x=round(s["K"][0], 1), K_z=round(s["K"][1], 1)))
    p = os.path.join(out, "load_cases_by_pose.csv")
    with open(p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # 機械限位 (最壞)
    phi30 = 96.0 / (R_CRANK / 1000.0 * math.sin(math.radians(30.0)))
    return rows, phi30


FEA_README = """# 01 連桿受力路徑 FEA 包

目的: 驗證平行四連桿整條受力路徑在原地跳 (膝扭力最高 96 N·m = RS04 峰值 80 %) 下的強度 / 疲勞。
手算結果與結論見 `../03_reports/承受能力評估.md` 最後兩節; 本資料夾給 FEA 軟體 (SOLIDWORKS Simulation / Ansys / Abaqus …) 用。

## 檔案
| 路徑 | 內容 |
|---|---|
| `step/` | 受力路徑零件 STEP (單位 mm, 機器人座標 = 組合件座標): 連桿、曲柄 L/R、銷 A/B、小腿 L/R、大腿 L/R、膝軸、膝套、膝馬達支架、墊片、整機參考組合件 |
| `step/motors/` | RS04 / RS03 簡化外形 (原廠 SIMPLE STEP), 當剛體 / 固定邊界用 |
| `step/hardware/` | 6800 / 6804 軸承外形 (SLDPRT, 參考) |
| `loads/load_cases_by_pose.csv` | 各姿勢 × 膝扭力 60/75/96 N·m 的連桿力、方向、銷 A/B/膝 K 座標 (cad/v1/kin.py 算) |
| `loads/exp_jump_*.json / .md` | 模擬實測: 每 2 ms 子步的峰值 (起跳 / 落地): 腿扭力、輪力、連桿力、每腿電流、機身 g |
| `bearings.md` | 連桿軸承選型 (定案 GE 10 C) 與規格 |

## 幾何 / 座標 (cad/v1/params.py)
- 原點 = 兩髖軸中點, +X 前, +Y 左, +Z 上; 大腿 = 連桿 = 320 mm, 曲柄 = 搖桿 R = 55 mm, 小腿 320 mm
- 連桿力 F = 膝扭力 / (0.055 m × |sin φ|), φ = 曲柄與大腿夾角; 連桿方向 = 大腿方向 (平行四連桿)
- 側向堆疊 (距機身側板外面): 大腿 1.5–13.5、**連桿 20–30**、曲柄 32–40 / 小腿 32–44、曲柄凸台 40–43 (鎖膝 RS04 輸出盤)
  → 銷 A (壓入曲柄) / 銷 B (壓入小腿) 都是**單剪懸臂**, 力線偏離曲柄 / 小腿中面 7–11 mm

## 材料
| 零件 | 材料 |
|---|---|
| 連桿、曲柄、小腿、大腿 | 7075-T6 (E 71.7 GPa, 降伏 503 MPa, 抗拉 572 MPa) |
| 銷 A/B、膝軸 | 鋼, 淬火研磨 ≥ 58 HRC (例 SUJ2 / ISO 8734 定位銷) |
| 連桿孔軸承 | **GE 10 C** 免維護關節軸承 10×19×9 (外環寬 6), C0 21.6 kN (現行 CAD 仍是 2×6800, 要改) |
| 膝樞軸 | 2×6804-2RS (20×32×7, C0 2.47 kN 各) |

## 建議載荷工況
| 工況 | 姿勢 | 膝扭力 | 連桿力 | 輪力 (每輪, 垂直) | 用途 |
|---|---|---|---|---|---|
| LC1 日常 | 站姿 d 334 (knee −117°, φ 70.7°) | 60 N·m | ≈ 1.2 kN (模擬跳躍實測峰值 1.7 kN) | 500 N (額定) | 疲勞 (10⁶ 次) |
| LC2 跳躍最大 | 深蹲 knee −152° (φ 35.8°) | 96 N·m | **3.0 kN** | 1000 N (峰值) | 靜強度 + 有限壽命 |
| LC3 最壞 | 撞機械限位 φ 30° | 96 N·m | **{phi30:.0f} N** | 1000 N | 靜強度 (不應發生) |

- 連桿受拉 / 受壓都要做 (蹬腿 / 落地方向相反); 方向向量看 csv 的 coupler_dir_x / z (A→B)
- 邊界建議: 膝 RS04 外殼 (膝馬達支架) 固定; 曲柄凸台 ↔ RS04 輸出盤用螺栓接合 (12-M5 / PCD) 或當剛性連結;
  膝扭力 = 曲柄上的力矩, 由連桿力平衡; 輪力加在小腿輪軸端 (RS03 固定環)
- 簡化: 銷與孔用接觸 (壓入配合可先 bonded), 軸承可簡化成同尺寸套筒 (GE 外環寬 6) 接觸

## 要看的地方 (手算的弱點, 3.0 kN)
| 位置 | 手算 | 判定 |
|---|---|---|
| **連桿孔眼** 外徑 24 / 孔 Ø19 → 壁 2.5 mm | 淨截面 60 MPa, ×3 應力集中 ≈ 180 MPa | 最弱, 疲勞臨界 → 建議外徑 32 |
| 銷 A/B 懸臂彎曲 (7 mm) | 214 MPa | 淬火銷 OK |
| 銷壓入孔 (曲柄 8 mm 長) | 孔邊壓力 ≈ 235 MPa | 反覆易磨蝕鬆動 |
| 曲柄尖端 (偏心 11 mm → 33 N·m) | 100–170 MPa | 尚可 |
| 連桿挫屈 (扣 8 mm 槽, 兩端球面鉸接) | Pcr ≈ 9.2 kN | 3.1 |
| 膝 RS04 輸出軸承 | 徑向 3 kN + 傾覆 ≈ 75 N·m | 原廠未公開 → 取 FEA 的軸承反力去問代理商 |

## 建議修改 (FEA 可做 A/B 比較)
1. 連桿孔眼外徑 24 → 32 (桿身維持 24), 拿掉中間 1.5 mm 擋肩, 改 GE 10 C 壓入 + 擋圈
2. 銷改有肩銷 + 端面 M5 壓墊圈, 或曲柄 / 小腿銷孔加凸台到 12–14 mm
3. 連桿端做 U 形叉 (雙剪): 銷彎矩、RS04 傾覆力矩大降 (側向堆疊要重排)
"""

BEARINGS_MD = """# 連桿孔軸承選型 (2026-12-11 定案 GE 10 C)

96 N·m 設計連桿力 3.0 kN (衝擊 3.5 kN)。

| 軸承 | d×D×B | 靜額定 C0 | 96 N·m s0 | 座孔改動 | 結論 |
|---|---|---|---|---|---|
| 6800-2RS ×2 (現行 CAD) | 10×19×5 | 1.68 kN | 0.5 | — | 不行 |
| HK1012 滾針 | 10×14×12 | 6.8 kN | 2.0–2.3 | Ø14、連桿加厚、銷當滾道要淬火 | 偏緊; 小角度擺動易壓痕 |
| NKI 10/16 | 10×22×16 | 12.5 kN | 4 | 太寬 | — |
| **GE 10 C (SKF) / GE10-UK (INA)** | **10×19×9, 外環寬 6** | **21.6 kN** (動 8.65 kN) | **≥ 6** | **沿用 Ø19** | **採用** (免維護 PTFE, 可吃軸向、容許歪斜) |
| GE 10 E | 10×19×9 | 40.5 kN | ≥ 11 | 沿用 Ø19 | 鋼對鋼要定期上油 |

來源: [SKF GE 10 C – RS](https://za.rs-online.com/web/p/plain-bearings/2176675) ·
[INA GE10-UK – RS](https://uk.rs-online.com/web/p/plain-bearings/2600290) ·
[SKF GE 10 E – RS](https://za.rs-online.com/web/p/plain-bearings/2131905) ·
[SKF NKI 10/16 – RS](https://uk.rs-online.com/web/p/roller-bearings/0514130) (正式定版前請對原廠型錄)
"""


# ------------------------------------------------------------------ 02 RL
RL_RUNS = {   # 交接要的模型 (只帶最終模型 + 正規化 + 設定 + 曲線, 不帶 checkpoints)
    "rl_v1_walk": ["model_last.zip", "model_bc.zip", "vecnorm.pkl", "progress.csv"],
    "rl_v2_jump": ["model_last.zip", "vecnorm.pkl", "env_cfg.json", "progress.csv", "train.log"],
}
JUMP_FILES = ["model_last.zip", "model_bc.zip", "vecnorm.pkl", "env_cfg.json", "cfg_override.json", "progress.csv",
              "train.log", "bc_pretrain.log", "capacity_eval.log"]

RL_README = """# 02 RL 訓練包 (MuJoCo + Stable-Baselines3 PPO)

資料夾結構跟原專案一樣 (`sim/rl`, `sim/mujoco`, `urdf/meshes`), 程式用相對路徑, 整包搬過去就能跑。
**路徑請放英文** (例 `D:/biped/02_RL_training`)。

## 安裝 (Python 3.10, 本機實際版本)
```
conda create -n mujoco_env python=3.10 -y
conda activate mujoco_env
pip install -r requirements.txt
```
Linux 也可以 (MuJoCo / SB3 跨平台); 影片要 ffmpeg (選用)。

## 關於顯卡 — 先看這段
目前的訓練是 **MuJoCo CPU 物理 + 小 MLP (PPO)**, 程式裡 `device="cpu"` 是刻意的:
瓶頸在物理模擬 (CPU), 小網路丟 GPU 反而更慢。所以在有顯卡的電腦上:
- **直接加速的是 CPU 核心數**: 用 `--envs` (平行環境數) / `--workers` (子程序數) 吃滿核心。
  原電腦 20 執行緒用 `--envs 32 --workers 8`; 例如 32 核可試 `--envs 64 --workers 16`
- **真正用到 GPU** 要移植到 Isaac Lab (數千個環境在 GPU 上平行, 快 10–100 倍) → 見 `sim/isaaclab/README.md`
  (URDF 在 `urdf/biped_wheel_v1.urdf`; 膝馬達映射、致動器模型、sim-to-sim 驗證流程都寫在那)

## 目前進度 (打包時)
{status}

## 常用指令 (在 `sim/rl` 底下執行; Windows 先 `set PYTHONIOENCODING=utf-8`)
```
# 原地跳逐級加高 (3 → 5 → 10 → 15 → 20 cm), 每階段練完自動評估, 過載就停; 總表 runs/capacity/jump_chain.md
python jump_stages.py --chain 15 20          # 從 15 cm 接著跑 (要有 runs/exp_jump_10cm/model_last.zip)
python jump_stages.py --stage 15 --dry       # 只印指令

# 單獨訓練 / 接續
python train.py --task jump --real --tq-cap 75 --h-range 0.03 0.15 --cpl-soft 3000 \\
       --name exp_jump_15cm --resume runs/exp_jump_10cm/model_last.zip --leg-std 0.15 --steps 5e6 --envs 32 --workers 8

# 承受能力評估 (每 2 ms 子步峰值: 扭力 / 輪力 / 連桿力 / 電流)
python capacity_eval.py --ctrl runs/exp_jump_10cm/model_last.zip --tag exp_jump_10cm --heights 0.03 0.05 0.08 0.10

# 訓練過程影片 (每個 checkpoint 一支, 帶受力儀表)
python progress_video.py --run runs/exp_jump_10cm
```

## 限制規則 (使用者規定, 程式已內建)
- 馬達峰值扭力只用 80 % (RS04 96 N·m / RS03 48 N·m), 平常在額定內; 各階段腿扭力硬上限 `--tq-cap` = 實機驅動器扭力限制
- 每輪力 額定 500 N / 峰值 1000 N (20 ms 平均)
- 連桿力: 15 cm 起連桿軸承 = GE 10 C, 軟上限 3000 N (膝樞軸 6804 限制), 過載 3400 N
- 版本命名: 有實質貢獻才叫 `rl_v<N>_<貢獻>`, 實驗叫 `exp_*`
- `train.py` 會呼叫 `autoaway.py` (原電腦的「我不在電腦前」模式); 這包沒有 tools/, 只會印一行「略過」, 不影響訓練
"""


def jump_status():
    p = os.path.join(RL, "runs", "capacity", "jump_chain.md")
    s = open(p, encoding="utf-8").read() if os.path.exists(p) else ""
    lines = [l for l in s.splitlines() if l.startswith("|") or l.startswith("**")]
    run = sorted(glob.glob(os.path.join(RL, "runs", "exp_jump_*cm")), key=lambda x: int(x.split("_")[-1][:-2]))
    todo = [os.path.basename(r) for r in run if not os.path.exists(os.path.join(r, "model_last.zip"))
            or not os.path.exists(os.path.join(RL, "runs", "capacity", os.path.basename(r) + ".json"))]
    t = "\n".join(lines) or "(還沒有總表)"
    if todo:
        t += "\n\n未完成 / 訓練中: " + ", ".join(todo) + " (打包當下的模型若存在也一起帶了; 原電腦練完會重新打包)"
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(ROOT), f"biped_wheel_v1_pack_{datetime.date.today():%Y%m%d}"))
    ap.add_argument("--no-zip", action="store_true")
    a = ap.parse_args()
    out = a.out
    if os.path.exists(out):
        shutil.rmtree(out)
    print("→", out)

    # 01 FEA
    f1 = os.path.join(out, "01_FEA_linkage")
    for n in FEA_STEP:
        cp(os.path.join(CAD, "print", f"v1_{n}.step"), os.path.join(f1, "step", f"v1_{n}.step"))
    for n in ("ROBSTRIDE_04_SIMPLE.step", "ROBSTRIDE_03_SIMPLE.step"):
        cp(os.path.join(CAD, "motors", n), os.path.join(f1, "step", "motors", n))
    for n in ("bearing_6800_10x19x5.SLDPRT", "bearing_6804_20x32x7.SLDPRT"):
        cp(os.path.join(CAD, "hardware", n), os.path.join(f1, "step", "hardware", n))
    for n in ("params.py", "kin.py"):
        cp(os.path.join(CAD, n), os.path.join(f1, "geometry_src", n))
    os.makedirs(os.path.join(f1, "loads"), exist_ok=True)
    _, phi30 = load_cases(os.path.join(f1, "loads"))
    for p in glob.glob(os.path.join(RL, "runs", "capacity", "exp_jump_*")):
        cp(p, os.path.join(f1, "loads", os.path.basename(p)))
    open(os.path.join(f1, "README_FEA.md"), "w", encoding="utf-8").write(FEA_README.replace("{phi30:.0f}", f"{phi30:.0f}"))
    open(os.path.join(f1, "bearings.md"), "w", encoding="utf-8").write(BEARINGS_MD)

    # 02 RL
    f2 = os.path.join(out, "02_RL_training")
    for p in glob.glob(os.path.join(RL, "*.py")) + [os.path.join(RL, "README.md")]:
        cp(p, os.path.join(f2, "sim", "rl", os.path.basename(p)))
    if os.path.isdir(os.path.join(RL, "docs")):
        cp(os.path.join(RL, "docs"), os.path.join(f2, "sim", "rl", "docs"))
    mj = os.path.join(ROOT, "sim", "mujoco")
    for p in glob.glob(os.path.join(mj, "*.py")) + glob.glob(os.path.join(mj, "*.xml")):
        cp(p, os.path.join(f2, "sim", "mujoco", os.path.basename(p)))
    cp(os.path.join(ROOT, "sim", "isaaclab", "README.md"), os.path.join(f2, "sim", "isaaclab", "README.md"))
    cp(os.path.join(ROOT, "urdf", "biped_wheel_v1.urdf"), os.path.join(f2, "urdf", "biped_wheel_v1.urdf"))
    cp(os.path.join(ROOT, "urdf", "meshes"), os.path.join(f2, "urdf", "meshes"))
    cp(os.path.join(ROOT, "urdf", "robot_summary.json"), os.path.join(f2, "urdf", "robot_summary.json"))
    os.makedirs(os.path.join(f2, "sim", "mujoco", "log"), exist_ok=True)
    runs = os.path.join(f2, "sim", "rl", "runs")
    for r, files in RL_RUNS.items():
        for n in files:
            cp(os.path.join(RL, "runs", r, n), os.path.join(runs, r, n))
    for r in sorted(glob.glob(os.path.join(RL, "runs", "exp_jump_*cm"))):
        b = os.path.basename(r)
        for n in JUMP_FILES:
            if os.path.exists(os.path.join(r, n)):
                cp(os.path.join(r, n), os.path.join(runs, b, n))
    cp(os.path.join(RL, "runs", "capacity"), os.path.join(runs, "capacity"))
    import mujoco, stable_baselines3, torch, gymnasium, numpy, cv2, matplotlib, PIL, cloudpickle   # noqa: E401
    req = [f"mujoco=={mujoco.__version__}", f"stable-baselines3=={stable_baselines3.__version__}",
           f"torch>={torch.__version__.split('+')[0]}", f"gymnasium=={gymnasium.__version__}", f"numpy=={numpy.__version__}",
           f"opencv-python=={cv2.__version__}", f"matplotlib=={matplotlib.__version__}", f"pillow=={PIL.__version__}",
           f"cloudpickle=={cloudpickle.__version__}"]
    open(os.path.join(f2, "requirements.txt"), "w", encoding="utf-8").write("\n".join(req) + "\n")
    open(os.path.join(f2, "README_RL.md"), "w", encoding="utf-8").write(RL_README.replace("{status}", jump_status()))

    # 03 reports
    f3 = os.path.join(out, "03_reports")
    for n in ("承受能力評估.md", "jump_chain.md", "torque_check.md", "rl_v2.md"):
        cp(os.path.join(RL, "runs", "capacity", n), os.path.join(f3, n))
    for r in sorted(glob.glob(os.path.join(RL, "runs", "exp_jump_*cm"))):
        b = os.path.basename(r)
        v = os.path.join(r, "videos")
        fin = os.path.join(v, "zz_final.mp4")
        if os.path.exists(fin):
            cp(fin, os.path.join(f3, "videos", f"{b}_final.mp4"))
        else:                                                   # 訓練中: 帶最新一支
            mp4 = sorted(p for p in glob.glob(os.path.join(v, "0*.mp4")) if ".tmp" not in p)
            if mp4:
                cp(mp4[-1], os.path.join(f3, "videos", f"{b}_訓練中_{os.path.basename(mp4[-1])}"))
        cp(os.path.join(v, "index.md"), os.path.join(f3, "videos", f"{b}_index.md"))
    cp(os.path.join(RL, "runs", "record", "rl_v2_stairs.mp4"), os.path.join(f3, "videos", "rl_v2_stairs.mp4"))
    for p in glob.glob(os.path.join(ROOT, "docs", "report", "*.pdf")):
        cp(p, os.path.join(f3, os.path.basename(p)))

    readme = f"""# 雙足輪式 v1 — 連桿結構分析 + RL 訓練交接包 ({datetime.date.today():%Y-%m-%d})

| 資料夾 | 給誰 | 內容 |
|---|---|---|
| `01_FEA_linkage/` | 結構分析軟體 (SOLIDWORKS Simulation / Ansys …) | 受力路徑零件 STEP、載荷工況 (各姿勢 × 扭力)、材料、邊界建議、手算弱點、軸承選型 → 先看 `README_FEA.md` |
| `02_RL_training/` | 有顯卡 / 多核心的電腦 | 原地跳 RL 訓練程式 + MuJoCo 模型 + 已練好的模型, 可直接接續 → 先看 `README_RL.md` (顯卡要移植 Isaac Lab 才用得上) |
| `03_reports/` | 人看 | 承受能力評估 (手算全過程)、逐級跳高總表、扭力確認、影片、設計 / RL 說明 PDF |

重點結論:
- 連桿軸承定案 **GE 10 C** 關節軸承 (10×19×9, C0 21.6 kN, 沿用 Ø19 座孔); 96 N·m 時連桿力 3.0 kN, 軸承 s0 ≥ 6
- 換軸承後最弱是 **連桿孔眼 (壁 2.5 mm)** 與 **懸臂銷**; **RS04 輸出軸承**額定未知 (最大不確定)
- 扭力 80 % 峰值 (96 N·m) 理想可跳 27–32 cm, 實際 15–20 cm, 日常建議 ≤ 15 cm

來源專案: `工作資料/雙足輪式_v1` (git: k_robot_v3)。重新打包: `python tools/make_pack.py`
"""
    open(os.path.join(out, "README.md"), "w", encoding="utf-8").write(readme)

    if not a.no_zip:
        z = shutil.make_archive(out, "zip", os.path.dirname(out), os.path.basename(out))
        print("zip →", z, f"{os.path.getsize(z) / 1e6:.0f} MB")
    tot = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs)
    print(f"完成 {tot / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
