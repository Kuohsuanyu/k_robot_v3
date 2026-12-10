# Isaac Lab 訓練環境（待做）

本機沒有 NVIDIA GPU → Isaac Lab 要在有 RTX 顯卡的電腦或雲端 GPU 上跑（見 `docs/規劃書.md` §6.4）。

移植要點：
1. 匯入 `../../urdf/biped_wheel_v1.urdf`（meshes 路徑相對於 urdf 資料夾；建議整個專案放英文路徑）。
   - `fix_base=False`，`merge_fixed_joints=True`，碰撞用 URDF 內的簡化 box/cylinder（不要用 mesh 碰撞）。
2. **膝馬達映射**：實機膝 RS04 控制小腿絕對角 `q_s = hip + knee`。
   - 動作：`[hip_L, kneeMotor_L, wheel_L, hip_R, kneeMotor_R, wheel_R]`。
   - 每個 physics step：`tau_m = Kp*(q_s* - (q_hip+q_knee)) - Kd*(dq_hip+dq_knee)`，
     施加 `effort_hip = tau_h + tau_m`、`effort_knee = tau_m`（用 explicit / custom actuator，不要用內建 implicit PD）。
3. 致動器：RS04 峰值 120 N·m、200 rpm；RS03 峰值 60 N·m、195 rpm；加上扭力-轉速包絡與 5–20 ms 延遲。
4. 先做 sim-to-sim：Isaac Lab 訓練 → 在 `../mujoco` 的同一個 MJCF 上跑 ONNX policy 驗證。
