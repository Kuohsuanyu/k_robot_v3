"""跳躍 / 上台階 RL 環境 (繼承 BipedWheelEnv 的速度追蹤 + 自平衡, 加上「跳躍指令」)。

仍然是盲的: 策略只看 IMU + 馬達回授 + 指令。跳躍指令 = (目標離地高度 h_cmd, 指令經過時間);
由上層 (操作員 / 之後的台階偵測) 決定何時跳、跳多高, RL 負責「怎麼蹲、怎麼蹬、怎麼落地站穩」。

馬達使用限制 (使用者要求):
  - 峰值扭力只用到 80% (RS04 96 N·m、RS03 48 N·m) → peak_frac = 0.8 硬限制
  - 平常運轉在額定內: 每顆馬達扭力平方做 10 s 指數平均 (≈ 繞組溫升的代理), RMS 超過額定就罰 (thermal)
  - 跳躍時母線電流一定超過 15 A 保險絲 → 不罰 (i_peak 移除), 但照樣記錄給分電板選型

觀測 = 走路環境 26 維 + [h_cmd / H_CMD_MAX, 跳躍窗口進度 0–1]
stairs (機率): 該回合在機器人正前方擺 1–4 階台階, 往前開, 輪子接近踢面時自動下跳躍指令 (模擬台階偵測)。
"""
import math

import mujoco
import numpy as np

import biped_env as be
import motor_model as mm

H_CMD_MIN, H_CMD_MAX = 0.03, 0.12      # 跳躍目標: 輪底離地 3–12 cm (80% 扭力極限約 14–15 cm)
WIN = 75                               # 跳躍窗口 1.5 s (蹲 → 蹬 → 飛 → 落地)
SIG_APEX = 0.03                        # 頂點高度誤差容許 (m)
W_APEX, W_NOJUMP = 30.0, -10.0         # 頂點獎 / 有指令卻沒跳
W_VZ = 3.0                             # 引導: 窗口內「最高上升速度」的增量 (總和有上限, 不能靠上下彈跳刷分)
JUMP_RELAX = 0.05                      # 窗口內功率 / 扭力 / 扭力變化率 / 動作變化率懲罰的縮放 (跳一次要 1–2 kW, 不放寬永遠學不會)
THERM_TAU = 10.0                       # 熱代理時間常數 (s): 繞組熱時間常數為數十秒, 單次 0.2 s 起跳尖峰不該算過熱, 反覆跳 / 長時間過載才會累積
W_THERM = 2.0
STEP_RISER = (0.03, 0.10)              # 台階高度 (m)
STEP_TREAD = (0.7, 1.0)                # 踏面深度 (m)
STEP_MARGIN = 0.03                     # 台階跳躍指令 = 踢面高 + 3 cm
TRIG_T = (0.55, 0.65)                  # 輪心預計 T 秒後到達踢面時下指令 ≈ 落地時刻 (蹲 0.24 + 蹬 0.14 + 飛 0.25 s)
STAIR_VX = (0.8, 1.0)                  # 上台階車速: 太慢的話, 輪子高過踢面的 ≈0.16 s 內走不完與踢面重疊的 ≈0.17 m
LIFT_VZ = 0.3                          # 離地瞬間機身上升速度 > 0.3 m/s 才算「跳」


class JumpEnv(be.BipedWheelEnv):
    def __init__(self, seed=None, stairs=0.0, push=True, a_wheel=24.0, randomize=True, visual=False, **kw):
        self.p_stairs = float(stairs)
        self._jump_reset_state()
        super().__init__(seed=seed, randomize=randomize, push=push, visual=visual, terrain=self.p_stairs > 0,
                         hard=False, a_wheel=a_wheel, **kw)
        self.peak_frac = 0.8
        m = self.m
        n0 = self.observation_space.shape[0]
        import gymnasium as gym
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n0 + 2,), np.float32)
        self.wheel_body = [m.body("wheel_L").id, m.body("wheel_R").id]
        self.wheel_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in self.wheel_body}
        self.r_wheel = float(max(m.geom_size[g, 0] for g in self.wheel_geoms if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER))
        self.trigger_fn = None          # 測試用: fn(env) -> h_cmd 或 None (取代隨機觸發)

    def _next_jump_time(self):
        return self.t + int(self.rng.integers(100, 200))

    def _jump_reset_state(self):
        self.j_t, self.h_cmd, self.c_max, self.flew, self.land_k = -1, 0.0, 0.0, False, 0
        self.vz_max, self.scored = 0.0, False
        self.prev_air, self.lift_up = False, False
        self.next_jump = 100
        self.ema = np.zeros(6)
        self.stairs_on, self.risers = False, []
        self.jump_log = []

    # ------------------------------------------------------------------ 台階
    def _build_stairs(self):
        rng = self.rng
        n = int(rng.integers(1, 5))
        riser = rng.uniform(*STEP_RISER)
        tread = rng.uniform(*STEP_TREAD)
        R = self._heading_vel()[4]
        yaw = math.atan2(R[1, 0], R[0, 0])
        c, s = math.cos(yaw), math.sin(yaw)
        x0 = rng.uniform(1.0, 2.0)                  # 第一個踢面在前方 x0
        items, self.risers = [], []
        for i in range(n):
            d_edge = x0 + i * tread
            cx = d_edge + be.PLAT_HX
            items.append(("plat", self.d.qpos[0] + c * cx, self.d.qpos[1] + s * cx, yaw, (i + 1) * riser))
            self.risers.append((d_edge, (i + 1) * riser, riser))
        self.set_obstacles(items)
        self.stair_origin, self.stair_yaw = self.d.qpos[:2].copy(), yaw
        self.fixed_cmd = None
        self.cmd = np.array([rng.uniform(*STAIR_VX), 0.0])

    def _stair_trigger(self):
        """輪心「預計 0.55–0.65 s 後」到達下一個踢面時下跳躍指令 = 落地時輪子剛好在台階上 (模擬台階偵測; 策略本身看不到台階)"""
        if not self.risers:
            return None
        c, s = math.cos(self.stair_yaw), math.sin(self.stair_yaw)
        xw = np.mean([self.d.xpos[b][:2] for b in self.wheel_body], 0) - self.stair_origin
        along = c * xw[0] + s * xw[1]
        d_edge, top, riser = self.risers[0]
        gap = d_edge - along                                      # 輪心到踢面的水平距離
        if gap < self.trig_dist():
            self.risers.pop(0)
            return riser + STEP_MARGIN
        return None

    def trig_dist(self):
        """觸發距離 = 車速 × 提前時間 (固定距離的話, 快的時候跳太晚撞踢面, 慢的時候跳太早落在台階前)"""
        return max(self._heading_vel()[0], 0.2) * self.trig_T

    def _relocate(self):
        if not self.stairs_on:
            super()._relocate()

    def _sample_cmd(self):
        if getattr(self, "stairs_on", False):
            self.cmd = np.array([self.rng.uniform(*STAIR_VX), 0.0])
            return
        super()._sample_cmd()

    # ------------------------------------------------------------------ gym
    def reset(self, seed=None, options=None):
        self._jump_reset_state()
        obs, info = super().reset(seed=seed, options=options)
        rng = self.rng
        self.next_jump = int(rng.integers(50, 150))
        self.trig_T = rng.uniform(*TRIG_T)
        if self.p_stairs > 0 and self.randomize and rng.random() < self.p_stairs:
            self.stairs_on = True
            self._build_stairs()
        return self._obs(), info

    def _obs(self):
        o = super()._obs()
        ph = (self.j_t / WIN) if self.j_t >= 0 else 0.0
        hc = (self.h_cmd / H_CMD_MAX) if self.j_t >= 0 else 0.0
        return np.concatenate([o, [hc, ph]]).astype(np.float32)

    def _clearance(self):
        z = []
        for b in self.wheel_body:
            x, y, zc = self.d.xpos[b]
            z.append(zc - self.r_wheel - (self.ground_z(x, y) if self.feat else 0.0))
        return min(z)

    def _base_h(self):
        x, y, z = self.d.qpos[:3]
        return z - (self.ground_z(x, y) if self.feat else 0.0)

    def _airborne(self):
        d = self.d
        for i in range(d.ncon):
            c = d.contact[i]
            if (c.geom1 in self.wheel_geoms and c.geom2 in self.ground_geoms) or \
               (c.geom2 in self.wheel_geoms and c.geom1 in self.ground_geoms):
                return False
        return True

    def step(self, action):
        # 觸發跳躍
        if self.j_t < 0:
            h = None
            if self.trigger_fn is not None:
                h = self.trigger_fn(self)
            elif self.stairs_on:
                h = self._stair_trigger()
            elif self.t >= self.next_jump:
                h = float(self.rng.uniform(H_CMD_MIN, H_CMD_MAX))
            if h is not None:
                self.j_t, self.h_cmd, self.c_max, self.flew, self.land_k = 0, float(h), 0.0, False, 0
                self.vz_max, self.scored = 0.0, False
                self.base_z0 = self._base_h()

        obs, _, term, trunc, info = super().step(action)
        rew = info["rew"]
        rew.pop("i_peak")                                        # 跳躍必然超過 15 A, 改由熱代理 + 80% 扭力限制
        tau = info["tau"]
        if self.t == 1:
            # 從「已經站了一陣子」的熱狀態開始: 實測 rl_v1 站立 / 行駛時腿扭力 RMS ≈ 額定 75–85 %, 輪 < 5 %
            self.ema = (mm._TRATED * np.array([0.8, 0.8, 0.1, 0.8, 0.8, 0.1])) ** 2
        self.ema += (tau ** 2 - self.ema) * (be.DT_PHYS * be.DECIM / THERM_TAU)
        over = np.maximum(np.sqrt(self.ema) / mm._TRATED - 1.0, 0.0)
        rew["thermal"] = -W_THERM * float(np.sum(over ** 2))

        air = self._airborne()
        c = self._clearance()
        if air and not self.prev_air:                            # 離地瞬間: 機身往上走才是真的跳
            self.lift_up = float(self.d.qvel[2]) > LIFT_VZ
        self.prev_air = air
        rew["jump_air"] = 0.0
        rew["jump_apex"] = 0.0
        rew["jump_unwanted"] = 0.0
        rew["jump_vz"] = 0.0
        if self.j_t >= 0:
            # 跳躍窗口: 放掉高度 / 垂直速度 / 姿勢的懲罰 (蹲下、蹬起本來就違反站姿)
            rew["height"] = rew["vz"] = rew["pose"] = 0.0
            for k in ("track_vx", "track_wz", "track_lin"):
                rew[k] *= 0.3
            for k in ("power", "torque", "dtau", "act_rate", "act_acc"):
                rew[k] *= JUMP_RELAX
            if not self.flew:
                # 引導項: 還沒離地前, 窗口內機身「最高上升速度」每創新高就給增量 (幫策略發現「蹲 → 蹬」);
                # 總和 = W_VZ × 最高速度, 上限為目標高度所需起跳速度 → 不能靠反覆彈跳刷分
                v_need = math.sqrt(2 * 9.81 * (self.h_cmd + 0.1))
                v = float(np.clip(self.d.qvel[2], 0.0, v_need))
                if v > self.vz_max:
                    rew["jump_vz"] = W_VZ * (v - self.vz_max)
                    self.vz_max = v
            # 起飛 = 輪子離地 > 2 cm 且「離地瞬間機身正在上升」
            # (快速收腿 / 下蹲時輪子會被拉離地好幾 cm, 但機身是往下掉的, 那不是跳;
            #  從蹲姿起跳時機身可能一直低於站立高度, 所以不能用「機身高於原高度」判定)
            if air and self.lift_up and c > 0.02 and not self.scored:
                self.flew = True
                self.c_max = max(self.c_max, c)
                rew["jump_air"] = 1.0 * min(c, self.h_cmd) / self.h_cmd
            if self.flew and not air:
                self.land_k += 1
            self.j_t += 1
            # 落地 5 步 (0.1 s) 就結算頂點獎; 窗口 (放寬懲罰) 持續到 1.5 s, 讓它有時間穩回來
            if self.flew and self.land_k == 5 and not self.scored:
                rew["jump_apex"] = W_APEX * math.exp(-((self.c_max - self.h_cmd) / SIG_APEX) ** 2)
                self.scored = True
                self.jump_log.append(dict(t=self.t, h_cmd=self.h_cmd, c_max=self.c_max, flew=True, fell=False))
            if self.j_t >= WIN or term:
                if not self.scored:
                    rew["jump_apex"] = W_NOJUMP if not self.flew else W_APEX * math.exp(-((self.c_max - self.h_cmd) / SIG_APEX) ** 2)
                    self.jump_log.append(dict(t=self.t, h_cmd=self.h_cmd, c_max=self.c_max, flew=self.flew, fell=bool(term)))
                self.j_t = -1
                self.next_jump = self._next_jump_time()
        elif air and c > 0.02:
            rew["jump_unwanted"] = -1.0

        r = sum(rew.values()) - (20.0 if term else 0.0)
        info["clear"], info["air"], info["therm"] = c, air, np.sqrt(self.ema) / mm._TRATED
        info["jump"] = (self.h_cmd, self.j_t)
        if "episode_stats" in info:
            js = [j for j in self.jump_log if j["flew"]]
            info["episode_stats"]["jumps"] = len(self.jump_log)
            info["episode_stats"]["jump_err"] = float(np.mean([abs(j["c_max"] - j["h_cmd"]) for j in js])) if js else float("nan")
        return self._obs(), float(r), term, trunc, info


if __name__ == "__main__":
    import time
    env = JumpEnv(seed=0, stairs=0.5)
    o, _ = env.reset()
    print("obs", o.shape, "r_wheel", env.r_wheel, "stairs", env.stairs_on, env.risers)
    t = time.time()
    n = 0
    for i in range(3000):
        o, r, te, tr, info = env.step(np.zeros(6))
        n += 1
        if te or tr:
            print("ep end", env.t, "fell" if te else "trunc", {k: v for k, v in info["episode_stats"].items() if k in ("jumps", "jump_err", "steps")})
            env.reset()
    print("ms/step", (time.time() - t) / n * 1e3)
