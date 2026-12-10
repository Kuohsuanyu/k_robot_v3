# RL 速度追蹤策略（前進 / 後退 / 左轉 / 右轉）

MuJoCo（CPU）+ gymnasium + stable-baselines3 PPO。本機沒有 NVIDIA GPU，所以用多行程 CPU 訓練。

## 檔案

| 檔案 | 內容 |
|---|---|
| `motor_model.py` | RobStride RS04 / RS03 致動器模型：扭力-轉速限制、相電流、母線電流 / 功率估算 |
| `biped_env.py` | gymnasium 環境：觀測、動作、獎勵、domain randomization、終止條件、每步電流紀錄 |
| `expert.py` | LQR 示範控制器（`sim/mujoco` 的 LQR）轉成環境動作空間 |
| `bc_pretrain.py` | 行為複製 + DAgger：用 LQR 示範初始化策略網路 |
| `train.py` | PPO 訓練（從零或從 BC 微調） |
| `vec_env.py` | 一個子行程跑多個環境的 VecEnv（Windows 行程間通訊延遲大，批次傳比較快） |
| `evaluate.py` | 固定指令序列評估：速度追蹤、扭力、相電流、每腿母線電流 → 圖 + CSV + JSON + 影片 |
| `runs/<name>/` | `model_last.zip`（策略）、`vecnorm.pkl`（觀測正規化）、`progress.csv`、`eval/` |

## 環境設計

**指令**：vx ∈ [−1, 1] m/s（前 / 後）、wz ∈ [−1.5, 1.5] rad/s（左 / 右轉），每 5 s 重抽；15 % 靜止、20 % 只前後、15 % 原地轉。

**觀測（26 維，只用實機有的感測）**

| 項目 | 維度 | 實機來源 |
|---|---|---|
| 重力方向（機身座標） | 3 | IMU 姿態 |
| 機身角速度 | 3 | IMU 陀螺儀 |
| 髖 / 膝馬達角 − 標稱站姿 | 4 | RobStride 編碼器（膝 = 小腿絕對角） |
| 髖 / 膝馬達角速度 | 4 | RobStride |
| 輪速 | 2 | RobStride |
| 上一個動作 | 6 | — |
| 指令 vx、wz | 2 | 搖桿 |
| 前進速度估計 vx | 1 | 輪速里程計 + IMU（模擬加 0.05 m/s 雜訊） |
| 速度誤差積分 ∫(vx − vx指令)dt，限幅 ±0.1 m | 1 | 由上一項在控制器內積分 |

> 最後兩項是第一版沒有的。沒有它們時策略無法消除穩態速度誤差（靜止時以 0.2 m/s 漂移、1.0 m/s 指令只跑到 0.4），因為 LQR 示範控制器靠的正是位置誤差積分，網路看不到就模仿不來。

**動作（6 維，50 Hz）** → RobStride MIT 模式可直接對應：

- 腿：髖 / 膝馬達角目標 = 標稱 ± 0.5 rad，PD kp 400、kd 10（kp 200 時腿被壓到 450 mm；K-Scale K-Bot RS04：kp 150、kd 8.7–24.7）
- 輪：輪速目標 ± 12 rad/s，速度環 kd 4 N·m/(rad/s)（MIT 模式 kp = 0）

**致動器模型**（`motor_model.py`，參數來自 K-Scale [ksim](https://github.com/kscalelabs/ksim) / [klab](https://github.com/kscalelabs/klab) 與 RobStride 規格表）

| | RS04（髖、膝） | RS03（輪） | 來源 |
|---|---|---|---|
| 峰值扭力 | 120 N·m | 60 N·m | ksim `max_torque` |
| 反射慣量 armature | 0.04 kg·m² | 0.02 kg·m² | ksim |
| 摩擦 frictionloss | 0.2 N·m | 0.2 N·m | ksim |
| 額定點 | 40 N·m @ 167 rpm | 20 N·m @ 180 rpm | 規格表（= ksim `max_velocity`） |
| 空載轉速 (48 V) | 200 rpm | 195 rpm | 規格表 |
| Kt | 120/90 = 1.33 N·m/A | 60/43 = 1.40 N·m/A | 峰值扭力 / 峰值相電流 |
| 相電阻（估） | 0.08 Ω | 0.21 Ω | 額定點效率 85 %、銅損 70 % 反推 |

扭力上限：低速 = 峰值；高速沿 (額定轉速, 額定扭力)→(空載轉速, 0) 的直線降額（反電動勢）；回生方向不受限。每 20 ms 依目前轉速更新 MuJoCo 致動器 `forcerange`。

**電流估算**：`I_相 = |τ|/Kt`；`P_母線 = τω/η (回充 ×η) + 1.5·R·I² + 2 W`；`I_腿 = Σ(該腿 3 顆 P) / 48 V`。

**獎勵**：速度追蹤 exp(−Δv²/0.025)×2、轉向追蹤 exp(−Δω²/0.06)×1（第一版 0.08 / 0.15 太寬，0.2 m/s 誤差仍拿 60 % 分，策略變懶）、側滑 / 垂直速度 / 滾轉、姿態（roll 重、pitch 輕）、髖高、左右腿對稱、偏離站姿、扭力²、**正母線功率**、動作變化率 / 加速度、存活；跌倒 −20。

**Domain randomization**：機身 −2..+4 kg、地面摩擦 0.5–1.25、腿 kp/kd ±15 %、輪 kd ±15 %、扭力上限 85–100 %、每 4–8 s 隨機推擾（±0.6 m/s）、IMU / 編碼器雜訊、初始朝向與速度。

## 訓練流程

輪式倒單擺一開始 < 1 s 就倒，PPO 從零學平衡在 16 個 CPU 環境上很慢（實測 0.2M 步後平均存活仍只有 ~1 s）。
所以採 **LQR 示範 → 行為複製 + DAgger → PPO 微調**：

1. `bc_pretrain.py`：LQR 在同一個環境（含隨機化 / 推擾）示範，網路只看實機觀測去模仿；DAgger 讓網路自己開、專家標註，修正分佈偏移。
2. `train.py --init`：從 BC 策略開始，先凍結策略只練價值網路，再用小學習率 / 小 clip 的 PPO 微調。
   **觀測正規化 (VecNormalize) 的 mean/var 要凍結在 BC 的值**，否則同一個網路看到的輸入會漂移，策略凍結中也會退化（實測暖機期跌倒率 0.07 → 1.0）。
3. 最後得到的是**單一神經網路策略**（不需要 LQR 在線）。

```bash
python bc_pretrain.py --name ppo_v2 --iters 8
python train.py --name ppo_v2 --init runs/ppo_v2/model_bc.zip --steps 6e6
python evaluate.py --run ppo_v2 --video
python evaluate.py --run ppo_v2 --expert --out runs/ppo_v2/eval_lqr   # LQR 基準
```

## 結果（`runs/ppo_v2`，BC + 6M 步 PPO，CPU 約 1.5 小時）

![eval](runs/ppo_v2/eval/eval_small.gif)

固定 37 s 指令序列（站立 → 前進 0.5 / 1.0 → 停 → 後退 0.6 → 原地左 / 右轉 → 前進 + 左 / 右轉 → 停），無隨機化、無推擾。完整影片：[eval.mp4](runs/ppo_v2/eval/eval.mp4)

| | LQR 基準 | BC（只模仿） | **PPO 微調後（最終）** |
|---|---|---|---|
| 37 s 跌倒 | 否 | 否 | **否** |
| vx 追蹤 RMSE | 0.184 m/s | 0.251 m/s | **0.165 m/s** |
| wz 追蹤 RMSE | 0.125 rad/s | 0.180 rad/s | **0.129 rad/s** |
| 髖高晃動 | 小 | ±50 mm 持續彈跳 | 只在指令切換時 |
| 每腿母線電流 平均 | 3.1 A | 5.4 A | **3.2 A** |
| 每腿母線電流 2 ms 峰值 | 8.4 A | 53 A | **27.8 A**（指令突變瞬間） |
| 全機平均 | 6.2 A | 10.7 A | **6.3 A** |

訓練中（含隨機化、推擾）：6M 步時跌倒率 0、每腿平均電流 4.5–5 A。

![tracking](runs/ppo_v2/eval/tracking.png)
![currents](runs/ppo_v2/eval/currents.png)

**扭力 / 電流（最終策略）**

| 馬達 | 扭力峰值 | 扭力 RMS | RMS / 額定 | 相電流峰值 |
|---|---|---|---|---|
| 髖 RS04 | 93–94 N·m | 32 N·m | 0.80 | 70 Apk |
| 膝 RS04 | 77–101 N·m | 33 N·m | 0.82 | 76 Apk |
| 輪 RS03 | 28–38 N·m | 3 N·m | 0.16 | 27 Apk |

**解讀**

- **每腿 15 A 保險絲夠用**：平均 3.2 A、99 % 時間 < 9.5 A；超過 15 A 的只有指令階躍（1.0 → 0、前進 + 轉向）的 < 0.1 s 尖峰。慢熔保險絲 15 A 可承受數倍額定電流數百 ms，不會斷，但實機搖桿指令要加斜率限制（例如 1 m/s²），尖峰會再小很多。
- **髖 / 膝靜態扭力 ≈ 32 N·m = RS04 額定的 80 %**：這是蹲在髖高 550 mm、膝蓋彎曲撐 31.7 kg 的代價（LQR 也一樣），連續運轉會發熱。降低方法：站高一點（膝較直、力臂短）、或加彈簧 / 重力補償。
- **輪 RS03 很輕鬆**（RMS 只有額定 16 %），平地平衡的電流主要花在腿上。
- 以上電流是由扭力 / 轉速經 `motor_model.py` 推估（Kt、相電阻、效率為規格表推估值），需以說明書 §4.4 電源供應器實測校正。

**實機部署注意**

- 策略只用 IMU（重力方向、角速度）、馬達編碼器、輪速里程計，輸出直接是 RobStride MIT 模式的位置 / 速度目標，50 Hz。
- 觀測正規化 `vecnorm.pkl` 要跟 `model_last.zip` 一起帶走。
- 模擬到實機的差距（馬達延遲、齒隙、IMU 偏移）還沒建模；上機前建議再加：動作延遲 10–20 ms 隨機化、IMU 偏移、地面坡度。

**這一路踩過的坑**（給之後改環境的人）

1. PPO 從零學：16 個 CPU 環境 0.2M 步仍只活 ~1 s → 改用 LQR 示範初始化。
2. BC 初始化後 PPO 一開始就崩（策略凍結也退化）→ VecNormalize 的觀測 mean/var 仍在更新，要凍結。
3. 策略靜止時漂 0.2–0.35 m/s、1 m/s 只跑到 0.4 → 觀測缺前進速度與速度誤差積分（LQR 靠它），補上。
4. PPO 拿追蹤換其他懲罰 → exp 追蹤核在大誤差時沒梯度，加線性追蹤懲罰。
