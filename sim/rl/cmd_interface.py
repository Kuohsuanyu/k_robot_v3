"""遙控指令介面: 「前、側」兩個平移向量 + 「旋轉」 (vx, vy, wz) → 策略指令 (vx, wz)。

雙足輪式是非完整約束: 兩輪同軸、腿只有前後擺 (髖 / 膝都是 pitch), 沒有側向自由度 → 不能直接橫移。
所以側向分量用「轉向追隨」實現 (跟差速車 / 平衡車的搖桿操作一樣):
  1. 平移向量 (vx, vy) = 想往哪個方向走、多快
  2. 期望方向 θ 與目前車頭的夾角 e → 偏航指令 wz = k·e (先轉過去), 前進速度 = |v|·cos(e) (夾角大時先不走)
  3. 向後的方向 (|e| > 90°) 預設用倒車追隨, 不原地轉 180°
  4. 旋轉 wz (右搖桿) 疊加; 只給旋轉 = 原地轉
兩種座標:
  field (預設): 平移向量以「開始遙控時的朝向」為準 (IMU 偏航), 推右就是往場地右邊走, 車頭會自己轉過去
  robot      : 以目前車頭為準; 推右 = 邊走邊右轉 (持續推會繞圈)

策略本身只看 (vx, wz) → 不用重訓; 實機 / 模擬 / 遙控器都走同一個轉換。
    m = CmdMapper(mode="field"); vx_cmd, wz_cmd = m(vx, vy, wz, yaw)
"""
import math

import numpy as np

VX_MAX, WZ_MAX = 1.0, 1.5          # 與 biped_env 指令範圍相同


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class CmdMapper:
    def __init__(self, mode="field", k_head=2.5, reverse=True, deadband=0.05, vx_max=VX_MAX, wz_max=WZ_MAX):
        assert mode in ("field", "robot")
        self.mode, self.k, self.reverse, self.db = mode, k_head, reverse, deadband
        self.vx_max, self.wz_max = vx_max, wz_max
        self.yaw0 = None

    def reset(self, yaw=0.0):
        """field 模式的參考朝向 = 現在的車頭"""
        self.yaw0 = yaw

    def __call__(self, vx, vy, wz, yaw=0.0):
        """vx 前 / vy 左 (m/s, 正 = 前 / 左), wz 旋轉 (rad/s, 正 = 左轉), yaw = 目前偏航 (rad, IMU) → (vx_cmd, wz_cmd)"""
        if self.yaw0 is None:
            self.reset(yaw)
        sp = math.hypot(vx, vy)
        if sp < self.db:                                     # 只有旋轉 (或靜止)
            return 0.0, float(np.clip(wz, -self.wz_max, self.wz_max))
        th = math.atan2(vy, vx)                              # 期望方向 (參考座標)
        e = _wrap(th - (_wrap(yaw - self.yaw0) if self.mode == "field" else 0.0))   # 相對車頭的夾角
        sgn = 1.0
        if self.reverse and abs(e) > math.pi / 2:            # 倒車追隨
            e, sgn = _wrap(e - math.pi), -1.0
        v = sgn * min(sp, self.vx_max) * max(math.cos(e), 0.0) ** 2   # 夾角大時先轉、不走
        w = self.k * e + wz                                  # robot 模式純側推: e = ±90° → 原地轉向那邊
        return float(np.clip(v, -self.vx_max, self.vx_max)), float(np.clip(w, -self.wz_max, self.wz_max))


if __name__ == "__main__":
    m = CmdMapper("field")
    m.reset(0.0)
    for vx, vy, wz, yaw in [(0.5, 0, 0, 0), (0, 0.5, 0, 0), (0, 0.5, 0, math.pi / 2), (-0.5, 0, 0, 0), (0, 0, 1.0, 0),
                            (0.5, 0.5, 0, math.pi / 4)]:
        print(f"vx {vx:5.2f} vy {vy:5.2f} wz {wz:4.1f} yaw {math.degrees(yaw):5.0f}° → 策略 (vx, wz) =",
              tuple(round(x, 2) for x in m(vx, vy, wz, yaw)))
