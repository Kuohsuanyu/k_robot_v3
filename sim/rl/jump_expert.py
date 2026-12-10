"""跳躍示範控制器 (給 BC + DAgger 用): rl_v1_walk 負責平衡 / 行駛 / 落地, 跳躍窗口內接管兩腿。

為什麼要示範: PPO 用白噪音探索, 找不到「先蹲、再全力蹬、離地後鎖腿」這種協調動作 (兩次嘗試 1.5M 步都沒學會)。
走路策略當初也是同一招 (LQR 示範 → BC + DAgger → PPO 微調)。

跳法 (實測校正, 80% 扭力限制、質量 / 增益 / 摩擦隨機化下):
  1. 蹲   12 步 (0.24 s): 腿動作在 8 步內平滑過渡到蹲姿 (太快收腿輪子會被甩離地, 那不是跳)
  2. 蹬   全力伸腿, 直到機身上升速度 vz ≥ v_t(h_cmd) (閉環; 開環固定步數在隨機化下誤差 0–16 cm)
  3. 鎖腿: 腿目標 = 當下角度, 不再蹬也不收, 整台靠動量離地
  4. 收腿: 一離地就把腿收到蹲姿 → 輪子相對機身再抬高, 同樣高度只要一半起跳速度 (省扭力),
     空中停留久 (上台階需要), 落地緩衝行程長; 機身開始下降 (vz < -0.4) 時放開
  5. 交回 rl_v1_walk 伸腿落地 + 站穩

v_t 對照 (收腿版, 6 個隨機種子平均, 標準差 1–2 cm; 蹬腿每 20 ms 一步, vz 一步約 +0.23 m/s 所以有量化):
  v_t 0.9 → 2.5 cm, 1.0 → 3.4, 1.1 → 5.5, 1.2 → 7.4, 1.3 → 8.6, 1.4 → 12
  (不收腿時要 v_t 2.0 才 13 cm)
台階: 車速 0.8–1.0 m/s, 輪心預計 0.55–0.65 s 後到踢面時觸發; 示範本身上台階成功率不高 (落在台階邊緣站不穩),
     這部分留給 PPO 微調去學
示範用「真實」機身 vz (特權資訊); 學生網路只看 IMU + 馬達回授, 要自己從觀測推出何時停止蹬腿。
"""
import os

import numpy as np

import biped_env as be

HERE = os.path.dirname(os.path.abspath(__file__))
WALK = os.path.join(HERE, "runs", "rl_v1_walk", "model_last.zip")

N_CROUCH, N_RAMP, N_PUSH_MAX, N_HOLD = 20, 16, 12, 8   # 蹲 20 步 (S 曲線 16 步): 輪峰值 1180 → ≤ 830 N
TUCK = True                       # 離地後收腿 (輪子抬高、空中停留久、落地行程長)
N_TUCK_MAX, TUCK_VZ = 14, -0.4    # 收腿直到機身下降速度 < -0.4 m/s (接近落地) 或 14 步
N_DRIVE, K_DRIVE = 0, 1.2         # 離地後到落地後 N_DRIVE 步: 輪轉速至少 = 指令車速 × K_DRIVE (不讓落地時煞車)
CROUCH = (0.66, -0.37)            # 蹲姿 (髖, 膝馬達) 動作
H_TAB = np.array([0.025, 0.034, 0.055, 0.074, 0.086, 0.12])     # 收腿版實測 (6 種子平均, 原地與 0.8 m/s 相近)
V_TAB = np.array([0.9, 1.0, 1.1, 1.2, 1.3, 1.4])
I_LAST_WHEEL = (18, 21)           # 觀測中 last_a 的兩個輪分量


def v_takeoff(h):
    return float(np.interp(h, H_TAB, V_TAB, left=0.9, right=2.1))


class JumpExpert:
    def __init__(self, env, walk_path=WALK):
        ep_len = be.EP_LEN
        import bench                     # bench 匯入時會把回合長度設成無限 (評估用), 訓練 / BC 要還原
        be.EP_LEN = ep_len
        self.env = env
        self.walk = bench.RLCtrl(walk_path)
        self.k_wheel = self.walk.a_wheel / env.a_wheel      # rl_v1 用 12 rad/s, 跳躍環境 24 → 輪動作 ×0.5
        self.reset()

    def reset(self):
        self.st, self.q_hold, self.k_hold, self.last_jt, self.k_land = "idle", None, 0, -1, 0

    def act(self, obs):
        env = self.env
        o = np.array(obs[:26], np.float32)
        for i in I_LAST_WHEEL:
            o[i] /= self.k_wheel                            # 走路網路看自己單位的上一步輪動作
        a = np.array(self.walk.act(o), float)
        a[[2, 5]] *= self.k_wheel
        jt = env.j_t
        if jt < 0:
            self.st, self.last_jt = "idle", -1
            return np.clip(a, -1, 1)
        if jt == 0 or self.last_jt < 0:
            self.st, self.k_hold = "crouch", 0
        self.last_jt = jt
        if self.st == "crouch":
            if jt < N_CROUCH:
                f = min(1.0, (jt + 1) / N_RAMP)
                f = f * f * (3 - 2 * f)                     # S 曲線: 下蹲開始 / 結束都平順, 輪子不會被「頓」一下
                a[[0, 3]] = (1 - f) * a[[0, 3]] + f * CROUCH[0]
                a[[1, 4]] = (1 - f) * a[[1, 4]] + f * CROUCH[1]
            else:
                self.st = "push"
        if self.st == "push":
            if env.d.qvel[2] < v_takeoff(env.h_cmd) and jt < N_CROUCH + N_PUSH_MAX:
                a[[0, 3]], a[[1, 4]] = -1.0, 1.0
            else:
                q, _, _ = env._motor_state()
                self.q_hold = np.clip((q - env.q0) / be.A_LEG, -1, 1)
                self.st, self.k_hold = "hold", 0
        if self.st == "hold":
            a[[0, 1, 3, 4]] = self.q_hold
            self.k_hold += 1
            if TUCK and env.prev_air and env.lift_up:
                self.st, self.k_hold = "tuck", 0
            elif self.k_hold >= N_HOLD:
                self.st = "land"
        if self.st in ("hold", "tuck"):
            self.k_land = 0
        if N_DRIVE and self.st in ("hold", "tuck", "land") and self.k_land < N_DRIVE and env.cmd[0] > 0.2:
            w = K_DRIVE * env.cmd[0] / env.r_wheel / env.a_wheel
            a[[2, 5]] = np.maximum(a[[2, 5]], w)
            if self.st == "land":
                self.k_land += 1
        if self.st == "tuck":
            a[[0, 3]], a[[1, 4]] = CROUCH
            self.k_hold += 1
            if env.d.qvel[2] < TUCK_VZ or self.k_hold >= N_TUCK_MAX:
                self.st = "land"
        return np.clip(a, -1, 1)


if __name__ == "__main__":
    import jump_env as je
    for stairs in (0.0, 1.0):
        env = je.JumpEnv(seed=3, stairs=stairs)
        ex = JumpExpert(env)
        res, falls = [], 0
        for ep in range(6):
            o, _ = env.reset(seed=100 + ep)
            ex.reset()
            for _ in range(1000):
                o, r, te, tr, info = env.step(ex.act(o))
                if te or tr:
                    falls += int(te)
                    break
            res += env.jump_log
        ok = [j for j in res if j["flew"]]
        err = np.mean([abs(j["c_max"] - j["h_cmd"]) for j in ok]) * 100 if ok else float("nan")
        print(f"stairs={stairs}: 跳 {len(ok)}/{len(res)}  平均誤差 {err:.1f} cm  跌倒 {falls}/6")
        for j in res[:8]:
            print(f"   目標 {j['h_cmd']*100:4.1f} cm → 實際 {j['c_max']*100:4.1f} cm  {'跌' if j['fell'] else ''}")
