"""LQR 示範控制器 → 轉成 RL 環境的動作空間 (給行為複製 / DAgger 用)。

輪: LQR 算出輪扭力 τ → 換成輪速目標 ω_t = ω + τ / kd (環境的輪速環 kd 相同, 扭力就一樣)
腿: 目標 = 標稱站姿 q0 + 積分補償 (抵銷重力負載造成的下沉, 同 wip_ctrl 的腿 PID)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "mujoco"))
from lqr_balance_demo import state  # noqa: E402
from wip_ctrl import GainSchedule  # noqa: E402

import biped_env as be  # noqa: E402

YAW_KP = 25.0
LEG_KI = 0.8          # rad / (rad·s); 3.0 會積分飽和把腿撐直、輪子離地


class LQRExpert:
    def __init__(self, env, state_fn=None):
        self.env = env
        self.state_fn = state_fn or state      # bench.py 可換成「實機感測」版本
        gs = GainSchedule(env.m)
        self.K = gs(be.H_NOM)
        self.reset()

    def reset(self):
        self.leg_i = np.zeros(4)

    def act(self, obs=None):
        env = self.env
        m, d = env.m, env.d
        phi, xd, phid, yaw, yawd = self.state_fn(m, d)
        phi += env.imu_bias          # 測試 IMU 偏移時, LQR 的傾角也一樣偏 (公平比較)
        dt = be.DT_PHYS * be.DECIM
        v_ref, w_ref = env.cmd
        # 位置誤差用環境裡的 x_err (同一個量也在策略觀測中, 示範控制器沒有隱藏狀態, BC 才學得起來)
        err = np.array([env.x_err, phi, xd - v_ref, phid])
        T = float(-self.K @ err)
        Ty = YAW_KP * (w_ref - yawd)
        tL, tR = T / 2 - Ty / 2, T / 2 + Ty / 2
        _, _, wv = env._motor_state()
        kd = be.WHEEL_KD * env.kd_scale
        a = np.zeros(6)
        q, _, _ = env._motor_state()
        self.leg_i = np.clip(self.leg_i + LEG_KI * dt * (env.q0 - q), -0.45, 0.45)
        a[[0, 1, 3, 4]] = self.leg_i / be.A_LEG
        a[2] = (wv[0] + tL / kd) / env.a_wheel
        a[5] = (wv[1] + tR / kd) / env.a_wheel
        if env.wheel_unclipped:      # 扭力模式: 輪不截斷 (環境另外依馬達扭力-轉速曲線限制)
            a[[0, 1, 3, 4]] = np.clip(a[[0, 1, 3, 4]], -1, 1)
            return a
        return np.clip(a, -1, 1)


if __name__ == "__main__":
    env = be.BipedWheelEnv(seed=3, randomize=True)
    ex = LQRExpert(env)
    falls, n_ep, err_v, err_w = 0, 0, [], []
    for ep in range(6):
        env.reset()
        ex.reset()
        for k in range(be.EP_LEN):
            o, r, te, tr, info = env.step(ex.act())
            err_v.append(info["vx"] - info["cmd"][0])
            err_w.append(info["wz"] - info["cmd"][1])
            if te or tr:
                break
        n_ep += 1
        falls += int(te)
        print(f"ep {ep}: {env.t} 步, {'跌倒' if te else '完成'}, 每腿平均 {info.get('episode_stats', {}).get('i_leg_mean')}")
    print("跌倒", falls, "/", n_ep, " vx RMSE", round(float(np.sqrt(np.mean(np.square(err_v)))), 3),
          " wz RMSE", round(float(np.sqrt(np.mean(np.square(err_w)))), 3))
