# k_robot_v3 — 雙足輪式機器人 (Wheeled Biped)

大輪徑輪式雙足：每條腿 **RS04 髖 + RS04 膝（平行四連桿）+ RS03 輪**，共 6 個 RobStride 致動器，20 吋碟煞前輪 + 充氣胎。
從 SolidWorks 實體設計 → 自動產生 URDF / MuJoCo 模型 → LQR 基準控制 → 停靠站架 → RL 速度追蹤策略 → 電路 / 分電板規劃，全部在這個 repo。

![hero](docs/figures/render/hero_standing.png)

| 項目 | 數值 |
|---|---|
| 整機質量 | 31.7 kg（SolidWorks 質量性質，含電池 / 電子等效外框） |
| 站姿髖高 | 588 mm（d = 334）；可蹲到 395 mm |
| 致動器 | 髖、膝：RobStride 04（峰值 120 N·m）×4；輪：RobStride 03（峰值 60 N·m）×2 |
| 輪 | 20" (ISO-406) 碟煞前輪、6 孔花鼓、充氣內胎，輪徑 0.508 m |
| 機身 | 3030 鋁擠方箱 L500 × 4 + 中層電子板 |
| 電源 | 48 V 13S 鋰電 + CAN 監控 BMS；XT60 → 整合分電板 PDB-S（左右腿各一路 15 A） |
| 主控 | Jetson Orin Nano；左腿 / 右腿各一路 1 Mbps CAN |
| 完整說明書 | [docs/report/雙足輪式v1_設計說明書.pdf](docs/report/雙足輪式v1_設計說明書.pdf)（22 頁，含拆解圖、模擬、電路） |


<!-- SHOWCASE:START -->

## 最新進度: 原地跳逐級加高 (自動更新)

> 最後更新 2026-12-11 17:28 · 每個階段練完自動評估, 過載 (每輪 20 ms > 1000 N / 連桿 > 3400 N / 撞限位 / 跌倒) 就停 · 腿扭力硬上限 = 實機驅動器扭力限制 · 15 cm 起連桿軸承 GE 10 C

**目前不過載的最高: 原地跳 17.6 cm** (階段 25 cm, 腿扭力上限 96 N·m)

| 3 cm 階段 — 完成 | 5 cm 階段 — 完成 | 10 cm 階段 — 完成 |
|---|---|---|
| [![3cm](docs/showcase/exp_jump_3cm.gif)](docs/showcase/exp_jump_3cm.mp4)<br>目標→頂點 cm: 3→5.3, 3→6.1, 3→6.0 | [![5cm](docs/showcase/exp_jump_5cm.gif)](docs/showcase/exp_jump_5cm.mp4)<br>目標→頂點 cm: 5→6.1, 5→5.3, 5→5.4 | [![10cm](docs/showcase/exp_jump_10cm.gif)](docs/showcase/exp_jump_10cm.mp4)<br>目標→頂點 cm: 10→11.1, 10→10.6, 10→10.6 |

| 15 cm 階段 — 完成 | 20 cm 階段 — 完成 | 25 cm 階段 — 完成 |
|---|---|---|
| [![15cm](docs/showcase/exp_jump_15cm.gif)](docs/showcase/exp_jump_15cm.mp4)<br>目標→頂點 cm: 15→16.1, 15→14.3, 15→7.6 | [![20cm](docs/showcase/exp_jump_20cm.gif)](docs/showcase/exp_jump_20cm.mp4)<br>目標→頂點 cm: 20→17.1, 20→18.4, 20→16.9 | [![25cm](docs/showcase/exp_jump_25cm.gif)](docs/showcase/exp_jump_25cm.mp4)<br>目標→頂點 cm: 25→18.9, 25→18.1, 25→17.2 |

| 階段 | 腿扭力上限 | 連桿軸承 | 各目標 → 實際頂點 (cm) | 最高 | 落地單輪力 20 ms | 連桿力 | 每腿電流 | 判定 |
|---|---|---|---|---|---|---|---|---|
| 3 cm | 60 N·m | HK1012 | 2→3.9, 3→4.5, 4→5.6 | **5.6** | 638 N | 1733 N | 18 A | ✓ 未過載 |
| 5 cm | 60 N·m | HK1012 | 3→4.0, 5→5.8, 6→6.3 | **6.3** | 638 N | 1593 N | 16 A | ✓ 未過載 |
| 10 cm | 65 N·m | HK1012 | 3→3.8, 5→5.6, 8→9.5, 10→11.3 | **11.3** | 972 N | 1687 N | 30 A | ✓ 未過載 |
| 15 cm | 75 N·m | GE10C | 5→6.2, 10→11.5, 12→13.5, 15→15.9 | **15.9** | 806 N | 2048 N | 37 A | ✓ 未過載 |
| 20 cm | 90 N·m | GE10C | 5→6.3, 10→11.8, 15→17.4, 20→15.3 | **15.3** | 836 N | 2169 N | 48 A | ✓ 未過載 |
| 25 cm | 96 N·m | GE10C | 5→5.7, 15→17.8, 20→17.6, 25→17.6 | **17.6** | 866 N | 2103 N | 40 A | ✓ 未過載 |

GIF 點下去是高畫質 mp4。詳細: [承受能力評估](sim/rl/runs/capacity/承受能力評估.md) · 產生程式: [tools/showcase.py](tools/showcase.py)

<!-- SHOWCASE:END -->

---

## 1. 機構設計

![iso](docs/figures/cad/robot_iso.png)

- **膝驅動 = 平行四連桿**：RS04 不是中空軸，所以髖 RS04 裝在機身內、膝 RS04 同軸放在大腿外側，經「曲柄–連桿–小腿搖臂」驅動小腿**絕對角**。膝馬達質量留在髖軸上，腿的轉動慣量最小。
  運動學：小腿絕對角 θs = 膝馬達角（`hip + knee`），見 [cad/v1/kin.py](cad/v1/kin.py)。
- **輪模組**：RS03 → 7075 碟片轉接座 → 160 mm 6 孔多孔碟片 → 現成碟煞花鼓；RS03 用鋁固定環 + PA-CF 半包覆罩殼 + 鋁管預壓鎖在小腿外側。
- **材料原則**：精度 / 螺紋 / 導熱用鋁（6061 / 7075），外殼與包覆用 PA-CF 列印；不開不必要的減重孔。
- 主組合件 `cad/v1/biped_wheel_v1.SLDASM`；加工 / 列印 STEP 在 [cad/v1/print/](cad/v1/print/)（檔名 `v1_零件_x數量.step`）。
- 完整 BOM、側向堆疊表、力矩估算：[cad/v1/README.md](cad/v1/README.md)。

![exploded](docs/figures/render/exploded_robot.png)

## 2. 停靠站架（Dock）

靜止時機器人坐到專用站架上，馬達幾乎不用出力，也可以從站架頂針充電。
3030 L300 × 4 + 6061 座板 + 左右導軌 + 前擋板，約 3.6 kg；導軌 + 擋板讓每次停靠位置一致（模擬重複精度 ±1 mm）。

| 停靠 | 起身離開 |
|---|---|
| ![dock](docs/figures/render/dock_approach_sequence.png) | ![leave](docs/figures/render/standup_leave_sequence.png) |

停靠策略（模擬驗證過）：在站架後方蹲到「懸空 6 mm」→ LQR 平衡滑入頂到前擋板 → 才坐下。坐著用輪子推、或平衡中壓著座板推都失敗（說明書 §5 有原因分析）。起身峰值 43 N·m。

## 3. 模擬（MuJoCo）

CAD 改了就重跑，模型由 SolidWorks 質量性質自動產生：

```
SolidWorks 組合件 → urdf/tools/sw_extract.py (質量/重心/慣量/變換)
                  → step2stl.py (網格) → gen_robot.py → URDF + MJCF + robot_summary.json
```

- **LQR 基準控制**（`sim/mujoco/lqr_balance_demo.py`、`wip_ctrl.py`）：輪式倒單擺 LQR + 依髖高排程增益 + 重心置中輪位 + 腿 PID；能平衡、前後、轉向、抗推 250 N。
- **地形**（`terrain_demo.py`）：坡道、減速丘、台階；0.8 m/s 以上可靠動量越過 3 cm 減速丘。

| 坡道 | 小型障礙物 |
|---|---|
| ![ramp](docs/figures/render/terrain_ramp_sequence.png) | ![obst](docs/figures/render/terrain_obstacles_sequence.png) |

渲染：`sim/blender/render_sim.py` 讀模擬軌跡驅動 Blender 4.4 Cycles，產生上面這些擬真圖。

## 4. 強化學習（`sim/rl/`）

PPO（stable-baselines3，CPU 多行程）。所有策略都是**盲的**（只用 IMU + 馬達回授 + 指令），地形 / 推擾當作擾動。

**版本**（`rl_v<N>_<貢獻>`，只有帶來新能力才開新版本；實驗用 `exp_*` 標示，見 [sim/rl/README.md](sim/rl/README.md)）

| 版本 | 貢獻 | 狀態 |
|---|---|---|
| **rl_v1_walk** | 前進 / 後退（vx）+ 左轉 / 右轉（wz）+ 自平衡；LQR 示範 → BC + DAgger → PPO | ✅ |
| **rl_v2_jump** | 指令式跳躍 3–12 cm + 跳上台階；峰值扭力只用 80 %、馬達熱代理懲罰 | ✅ 正式 |

| 項目 | 設定 |
|---|---|
| 觀測 (26) | IMU 重力方向、角速度、髖 / 膝馬達角與角速度、輪速、上一個動作、指令、前進速度估計、速度誤差積分 — **只用實機拿得到的量** |
| 動作 (6, 50 Hz) | 腿：髖 / 膝馬達角目標 → MIT 模式 PD（kp 400、kd 10）；輪：輪速目標 → 速度環（kd 4） |
| 扭力 | 每 20 ms 依 RS04 / RS03 **扭力-轉速曲線**更新上限（反電動勢降額），不會出現馬達做不到的扭力 |
| 致動器參數 | armature、frictionloss、峰值扭力、最高轉速取自 K-Scale [ksim](https://github.com/kscalelabs/ksim) / [klab](https://github.com/kscalelabs/klab) 的 RobStride 參數 |
| 隨機化 | 機身質量 −2..+4 kg、地面摩擦 0.5–1.25、kp/kd ±15 %、扭力上限 85–100 %、隨機推擾、感測雜訊 |
| 獎勵 | 速度 / 轉向追蹤（exp 核 + 線性項）、姿態、髖高、左右對稱、扭力、**母線功率**、動作平滑、存活 |
| 訓練流程 | 從零 PPO 在 CPU 上太慢 → **LQR 示範 → 行為複製 + DAgger → PPO 微調**，最後是單一神經網路策略 |

### 電流估算（`sim/rl/motor_model.py`）

每 2 ms 由模擬扭力 τ 與轉速 ω 算：

- 相電流 `I_ph = |τ| / Kt`（Kt：RS04 120/90、RS03 60/43 N·m/A，與 KBot 實機量測程式一致）
- 母線功率 `P = τω / η（回充時 × η）+ 1.5·R·I_ph² + 待機`，η = 0.9，相電阻 R 由規格表額定點反推（RS04 ≈ 0.08 Ω、RS03 ≈ 0.21 Ω）
- **左腿 / 右腿母線電流 = 該腿 3 顆的 P 加總 / 48 V** → 直接對應分電板每腿 15 A 保險絲

> 相電阻與效率是估計值，要用說明書 §4.4 的電源供應器實測校正。

### rl_v1_walk 結果

![rl](sim/rl/runs/rl_v1_walk/eval/eval_small.gif)

| | LQR 基準 | **RL 策略（BC + 6M 步 PPO）** |
|---|---|---|
| 37 s 指令序列跌倒 | 否 | **否** |
| vx / wz 追蹤 RMSE | 0.184 m/s / 0.125 rad/s | **0.165 m/s / 0.129 rad/s** |
| 每腿母線電流 平均 / 2 ms 峰值 | 3.1 A / 8.4 A | **3.2 A / 27.8 A**（指令突變瞬間） |
| 髖 / 膝扭力 RMS | 32 N·m（額定 80 %） | 32 N·m（額定 80 %） |

**LQR（左）vs RL（右）並排**：

![compare](sim/rl/runs/rl_v1_walk/compare/compare_small.gif)

RL 變好的：加減速穩定時間 1.0–1.2 s → 0.5–0.7 s、穩態速度誤差 0.03 → ~0、轉向穩態誤差 0.17 → 0.02 rad/s、起步不下沉；耗能幾乎相同（+2 %）。
RL 較差的：指令突變時每腿電流尖峰 8.4 → 27.8 A、髖高晃動 6.8 → 12.8 mm。

完整曲線、逐段比較、扭力表、解讀與踩坑紀錄見 [sim/rl/README.md](sim/rl/README.md)；影片：[並排](sim/rl/runs/rl_v1_walk/compare/compare.mp4)、[純 LQR](sim/rl/runs/rl_v1_walk/eval_lqr/eval.mp4)、[純 RL](sim/rl/runs/rl_v1_walk/eval/eval.mp4)。

### 耐推 / 自平衡測試：RL 強項 vs LQR 限制（`bench.py`）

15 種擾動逐級加大、每級 5 次（≥ 4 次沒倒才算過）。「LQR 實機」= 重心用標稱質量、速度用輪編碼器（實機拿得到的資訊）。左 LQR 實機、右 RL v1：

![bench](sim/rl/runs/bench/lqr_real_vs_rl_v1/highlight.gif)

日常等級（推 ≤ 200 N、撞擊 ≤ 1 m/s、負重 ≤ 10 kg、落下 ≤ 20 cm；單輪 > 1000 N 算輪過載）：推、撞、負重、落下、低摩擦**兩者全過**。差別在：

| 場景 | LQR 實機 | RL v1 | 誰強 / 為什麼 |
|---|---|---|---|
| 台階下 | 12.5 cm（輪過載） | **≥ 20 cm** | RL：輪子離地時 LQR 的輪編碼器速度錯誤、落地太硬 |
| IMU 俯仰偏移 | 2° | **6°** | RL：LQR 把偏移當成真的傾斜而一路漂走 |
| 單輪凸塊 | **6 cm** | 4 cm | LQR |
| 台階上 / 斜坡 | 1 cm / 2.5° | 1 cm / 2.5° | 都不行（盲走、沒有跳）→ rl_v2_jump / rl_v3_terrain |

設計負載與測試範圍的理由：[sim/rl/docs/05_設計負載與安全限制.md](sim/rl/docs/05_設計負載與安全限制.md)。
完整 15 場景表、長條圖、並排影片：[sim/rl/README.md](sim/rl/README.md)、[bench.mp4](sim/rl/runs/bench/lqr_real_vs_rl_v1/bench.mp4)

```bash
cd sim/rl
python bc_pretrain.py --name rl_v1_walk --iters 8                          # LQR 示範 → BC + DAgger (~15 分)
python train.py --name rl_v1_walk --init runs/rl_v1_walk/model_bc.zip --steps 6e6   # PPO 微調, 16 環境 / 4 子行程, 約 1000 步/秒
python evaluate.py --run rl_v1_walk --video                               # 固定指令序列評估 → eval/*.png、summary.json、mp4/gif
python bench.py --models lqr_real runs/rl_v1_walk/model_last.zip --video     # 耐推測試 + 並排影片
python pipeline.py --run                                                  # 依序: rl_v2_jump → rl_v3_terrain → rl_v4_dock (每階段自動評估)
python jump_eval.py --ctrls jump_expert runs/rl_v2_jump/model_last.zip --names 示範 rl_v2   # 跳躍 / 台階評估
python motor_model.py                   # 馬達模型自我檢查
```

### rl_v2_jump 結果：指令式跳躍 + 跳上台階

| ![jump](docs/figures/render/rl_jump_apex_closeup.png) | ![stairs](docs/figures/render/rl_stairs_sequence.png) |
|---|---|
| 行進中依指令跳 12 cm 的頂點（整台離地） | 開過去、自動下跳躍指令、跳上台階 |

- **平地跳躍**：目標 3 / 6 / 9 / 12 cm → 實際 3.2 / 7.1 / 9.7 / 12.8 cm（原地），24/24 都跳起、沒跌倒；單輪法向力峰值 ≤ 770 N（上限 1000 N）。跳躍示範 → BC → PPO 2000 萬步。
- **跳上台階**（1–4 階、3–10 cm，40 回合）：成功 10/40（跳躍示範控制器 5/40、BC 2/40），輪過載回合 21 → 5。**仍是弱點**：盲策略看不到台階深度，多階連跳常落在踢面邊緣。
- 耐推能力不變；但地形評估的上坡（13.6° → 7.2°）、大碎石、起伏退步（只練平地 + 台階造成遺忘）→ 交給 rl_v3_terrain 的地形課程。
- 詳細：[sim/rl/README.md](sim/rl/README.md#rl_v2_jump指令式跳躍--跳上台階)

## 5. 電路規劃

![power](docs/figures/elec/power.png)

- **分電板 PDB-S**（無人機 PDB 式整合板）：XT60 → TVS + 主保險絲 30 A → LM5069 熱插拔（防火花上電，取代接觸器；急停拉 UVLO 直接切馬達電）→ **左 / 右腿各一路 15 A** → 腿根分線電容板（1 分 3 + 470 µF）→ 3 顆馬達。
- 訊號區（CAN 埠、BMS 收發器、急停光耦）在同一塊板，中間 V-cut，必要時可掰開成獨立訊號板。
- **BMS 走獨立 CAN-C**（Jetson 內建 CAN），低電量自動回站架。
- **定版前先實測**：用電源供應器讓機器人做到各姿態量電流，再決定保險絲 / 線徑 / 板子尺寸（接線見 `docs/figures/elec/bench.png`）。
- 參考：RoboParty [RP1_hardware](https://github.com/Roboparty/RP1_hardware)（依部位分段 CAN-FD、電機端電容板、急停不經 OS）、mjbots [power_dist](https://github.com/mjbots/power_dist)。
- 圖由 [docs/figures/elec/gen_elec.py](docs/figures/elec/gen_elec.py) 產生，可直接用 draw.io 編輯 `.drawio`。

## 6. 資料夾

```
k_robot_v3/
├─ README.md
├─ cad/v1/                 SolidWorks 主檔 + 零件；README.md 有 BOM / 力矩 / 堆疊
│  ├─ print/               加工 / 列印 STEP
│  ├─ dock/                停靠站架組合件 + BOM
│  ├─ concept/             build123d 概念模型 (站架間隙檢查)
│  ├─ hardware/ motors/ envelopes/   外購件、馬達、電池 / 電子等效外框
│  └─ renders/             SolidWorks 截圖
├─ urdf/                   自動產生的 URDF、43 個 STL、robot_summary.json、tools/ (CAD → URDF)
├─ sim/
│  ├─ mujoco/              MJCF、LQR 基準、停靠 / 起身狀態機、地形測試、報告圖
│  ├─ rl/                  RL 環境、馬達 / 電流模型、PPO 訓練與評估
│  └─ blender/             以模擬軌跡驅動的 Blender 渲染
└─ docs/
   ├─ 規劃書.md            目標、里程碑、採購、訓練計畫、風險
   ├─ report/              設計說明書 (HTML → PDF)
   └─ figures/             CAD、渲染、模擬、電路、文獻圖
```

## 7. 快速開始

環境：conda env `mujoco_env`（mujoco 3.2、gymnasium、stable-baselines3、torch CPU）。

```bash
cd sim/mujoco
python check_model.py              # 檢查模型: 質量、關節範圍、站姿、重心
python lqr_balance_demo.py --view  # LQR 平衡, 方向鍵 ↑↓ 前後、←→ 轉向
python dock_standup_demo.py        # 停靠 → 坐下 → 起身 → 離開
python terrain_demo.py             # 坡道 / 減速丘 / 台階
```

> MuJoCo 不能直接開含中文的路徑，所以一律透過 `load_model.py` 把 XML + STL 讀進記憶體再載入。

### 關節約定（URDF / MJCF / 實機一致）

- 基座座標：x 前、y 左、z 上；所有關節繞 +y，角度從「垂直向下」量，正 = 往後擺。
- `hip` = 大腿角（5°..120°）；`knee` = 小腿相對大腿（−157.8°..−37.8°）；`wheel` 連續。
- **膝馬達控制的是小腿絕對角 `hip + knee`**；MJCF 用 fixed tendon 表示。

## 8. 進度與下一步

- [x] SolidWorks 整機 + 停靠站架、加工 STEP
- [x] URDF / MJCF 自動產生；LQR 平衡、停靠 / 起身、地形模擬
- [x] Blender 擬真渲染、設計說明書 PDF
- [x] 電路規劃（PDB-S、CAN、BMS、實測計畫）
- [x] RL 環境 + 馬達電流模型 + PPO 速度追蹤（前後 / 轉向）= rl_v1_walk
- [x] 耐推 / 自平衡測試平台（15 種擾動，LQR 理想 / 實機 vs RL）
- [x] rl_v2_jump：指令式跳躍 3–12 cm（誤差 ≤ 1 cm）+ 跳上台階（成功 10/40，仍是弱點）
- [ ] rl_v3_terrain：地形課程 + 架構升級（10 幀歷史 + 特權 critic）
- [ ] 電池 + CAN BMS 選型 → 更新 CAD 外框
- [ ] 電源供應器實測電流 → 分電板定版
- [ ] 實機控制骨架（CAN 驅動、IMU、看門狗）→ 吊架測試 → 實機平衡

## 參考

1. K. Nam et al., “RAIWAY: A Large-Wheeled Bipedal Robot with Contact-Informed Blind Locomotion,” RA-L 2026.
2. V. Klemm et al., “Ascento: A Two-Wheeled Jumping Robot,” ICRA 2019.
3. N. Rudin et al., “Learning to Walk in Minutes Using Massively Parallel Deep RL,” CoRL 2021.
4. K-Scale Labs: [ksim](https://github.com/kscalelabs/ksim)、[klab](https://github.com/kscalelabs/klab)（RobStride 致動器參數）。
5. RoboParty [RP1_hardware](https://github.com/Roboparty/RP1_hardware)、mjbots [power_dist](https://github.com/mjbots/power_dist)（電源架構參考）。

文獻圖片（`docs/figures/paper/`）僅作說明書中的學術引用，版權屬原作者。
