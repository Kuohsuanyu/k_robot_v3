"""地形 + 站架起步 RL 環境 (繼承 JumpEnv: 速度追蹤 + 自平衡 + 跳躍指令)。

仍然是盲的 (觀測與 JumpEnv 相同 28 維)。地形只當擾動; 唯一的「地形資訊」是台階邊緣自動下的跳躍指令
(模擬之後的台階偵測: 前方 0.15–0.35 m 地面在 10 cm 內升高 > 2.5 cm → 跳 升高量 + 3 cm)。

每回合:
  - 機率 p_dock: 從坐在停靠站架上開始 (腿收著、輪子離地 2 cm) → 先 1.5–4 s 原地 (要自己伸腿、起身、平衡)
    → 再給前進指令開離站架。
  - 其他: 從某一列地形 (terrain.ROWS) 的某一難度格子中心出生, 隨機指令開出去。
課程: 每一列地形各自一個等級; 回合沒倒且移動 > 2 m → 升級, 倒了 → 降級 (legged_gym 做法)。

    env = TerrainEnv(seed=0, p_dock=0.2)
    env = TerrainEnv(seed=0, rows=["gravel_l"], fixed_level=3, randomize=False)   # 評估用: 指定地形 / 等級
"""
import math
import re

import mujoco
import numpy as np

import biped_env as be
import jump_env as je
import terrain as tr
from wip_ctrl import leg_ik

H_DOCKED = 0.404               # 站架上收腿的髖高 (sim/mujoco/dock_standup_demo.py)
BASE_ON_SADDLE = 0.339 + 0.086 - 0.002
EDGE_RISE = 0.025              # 自動跳躍: 前方 10 cm 內升高超過這個值 = 台階邊緣
# ---- 樓梯模式 (2026-12-11 使用者要求): 上樓梯 = 兩輪一起出力滾上去、每級穩住; 下樓梯 = 平衡為主; 都不用跳
# 實測 (rl_v2 關掉跳躍): 純滾只上得了 ≈ 4 cm 級 (μ≈1 時單輪滾上理論 ≈ 0.29 R = 7 cm), 更高要腿配合 (抬身 / 前傾);
# 下樓梯滾得下去但落地單輪 1190–1560 N (> 1000 過載) → 要學軟著陸
STAIR_ROWS = ("stairs_up", "stairs_down")
W_STAIR_SYM = 2.0              # 左右腿角度差、左右輪速差 (兩輪同步出力, 正對台階)
W_STAIR_YAW = 0.5              # 偏航角速度 (不要歪著上 / 下)
W_STAIR_STAB = 0.3             # 俯仰角速度² + 垂直速度² (每上 / 下一級後穩住)
W_STAIR_AIR = 1.0              # 兩輪同時離地 (不要用跳的 / 飛下去)
W_DOWN_PITCH = 4.0             # 下樓梯: 額外姿態懲罰 (原本 pitch 2.0 → 6.0, 平衡為主)
W_DOWN_LOAD = 2.0              # 下樓梯: 額外輪力過載懲罰 (落地要軟)
STAIR_VX = dict(stairs_up=(0.3, 0.8), stairs_down=(0.2, 0.5))   # 樓梯上的前進指令 (下樓慢)


class TerrainEnv(je.JumpEnv):
    def __init__(self, seed=None, p_dock=0.0, rows=None, fixed_level=None, jump_rate=0.3, terrain_seed=None,
                 push=True, randomize=True, visual=False, a_wheel=24.0, auto_jump=True, **jkw):
        # jkw: 實機限制 (real / tq_cap / cpl_soft / link_bearing / h_range) 透傳給 JumpEnv; 地形要跑, 不鎖原地
        jkw.setdefault("inplace", False)
        self.T = tr.Terrain(seed=terrain_seed if terrain_seed is not None else (seed or 0))
        self.train_rows = [r for r in (rows or tr.ROWS) if r != "dock"]
        self.p_dock = p_dock
        self.fixed_level = fixed_level
        self.jump_rate = jump_rate
        self.auto_jump = auto_jump
        from dock_scene import dock_geoms

        def hook(xml):
            xml = self.T.xml(xml, dock_geoms)
            # 機身盒也跟站架 (contype 2) 碰撞
            return re.sub(r'(<geom class="collision" type="box"[^>]*)/>', r'\1 conaffinity="3"/>', xml, count=1)
        super().__init__(seed=seed, stairs=0.0, push=push, a_wheel=a_wheel, randomize=randomize, visual=visual,
                         scene_hook=hook, **jkw)
        m = self.m
        self.T.upload(m)
        world = {g for g in range(m.ngeom) if m.geom_bodyid[g] == 0}
        terr = {m.geom("terrain").id} | {m.geom(f"fric{k}").id for k in range(len(self.T.boxes))}
        self.ground_geoms = {self.floor} | terr
        self.bad_geoms -= world
        self.fric_mu = {m.geom(f"fric{k}").id: b[4] for k, b in enumerate(self.T.boxes)}
        self.level = {r: 0 for r in self.train_rows}
        self.feat = [dict(kind="hfield")]          # 讓父類別用 ground_z 算相對高度
        self.row, self.lvl_now, self.docked, self.spawn = None, 0, False, np.zeros(2)
        self.dock_hold = 0

    # ---------------------------------------------------------------- 地形
    def ground_z(self, x, y):
        return self.T.height(x, y)

    def _hide_obstacles(self):
        pass

    def _relocate(self):
        pass

    # ---------------------------------------------------------------- reset
    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.feat = [dict(kind="hfield")]
        m, d, rng = self.m, self.d, self.rng
        for g, mu in self.fric_mu.items():                     # 父類別把所有地面摩擦設成同一個隨機值, 摩擦方塊要還原
            m.geom_friction[g, 0] = mu
        opt = options or {}
        self.docked = opt.get("dock", self.p_dock > 0 and rng.random() < self.p_dock)
        if self.docked:
            self._spawn_dock(opt.get("dock_idx", int(rng.integers(len(self.T.docks)))))
        else:
            row = opt.get("row") or self.train_rows[int(rng.integers(len(self.train_rows)))]
            lvl = opt.get("level", self.fixed_level if self.fixed_level is not None else self.level[row])
            self._spawn_tile(row, int(lvl))
        self.next_jump = 10 ** 9 if (self.docked or self.row in STAIR_ROWS) else self._next_jump_time()
        if self.row in STAIR_ROWS:
            self._sample_cmd()                                  # 父類別 reset 時還不知道在樓梯上
        return self._obs(), info

    def _next_jump_time(self):
        if self.jump_rate <= 0:
            return 10 ** 9
        return self.t + int(self.rng.integers(100, 200) / self.jump_rate)

    def _move_robot(self, dx, dy, dz, yaw=None):
        d = self.d
        d.qpos[0] += dx
        d.qpos[1] += dy
        d.qpos[2] += dz
        if yaw is not None:
            d.qpos[3:7] = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
        mujoco.mj_forward(self.m, d)

    def _spawn_tile(self, row, lvl):
        self.row, self.lvl_now = row, lvl
        cx, cy = self.T.tile_center(row, lvl)
        rng = self.rng
        x = cx + (rng.uniform(-0.3, 0.3) if self.randomize else 0.0)
        y = cy + (rng.uniform(-0.3, 0.3) if self.randomize else 0.0)
        # 腳下地面 (輪子附近取最高點, 碎石上不要卡進石頭裡)
        zg = max(self.T.height(x + ox, y + oy) for ox in (-0.3, 0.0, 0.3) for oy in (-0.25, 0.0, 0.25))
        yaw = None
        if row in STAIR_ROWS:                                   # 正對踢面: 0/90/180/270° (± 4° 隨機)
            yaw = math.pi / 2 * int(rng.integers(4)) + (math.radians(rng.uniform(-4, 4)) if self.randomize else 0.0)
        self._move_robot(x - self.d.qpos[0], y - self.d.qpos[1], zg + 0.01, yaw=yaw)
        self.spawn = np.array([x, y])

    def _spawn_dock(self, k):
        """坐在站架上: 機身底壓在座板、腿收到 h = 0.404 (輪子離地約 2 cm)、朝 +x (站架出口)"""
        self.row, self.lvl_now = "dock", 0
        m, d = self.m, self.d
        x, y = self.T.docks[k]
        be.set_pose(m, d, x=x, y=y, h=H_DOCKED, xw=self.xw0)
        d.qpos[2] = BASE_ON_SADDLE
        hip, knee = leg_ik(H_DOCKED, self.xw0)
        q_dock = np.array([hip, hip + knee, hip, hip + knee])
        a_leg = np.clip((q_dock - self.q0) / be.A_LEG, -1, 1)
        self.last_a = np.concatenate([[a_leg[0], a_leg[1], 0.0, a_leg[2], a_leg[3], 0.0],
                                      np.zeros(self.action_space.shape[0] - 6)])   # vimp: 剛性動作 0 = 標稱
        self.last_last_a = self.last_a.copy()
        d.ctrl[self.act_id] = np.concatenate([q_dock, [0.0, 0.0]])[[0, 1, 4, 2, 3, 5]]
        mujoco.mj_forward(m, d)
        for _ in range(150):                                    # 0.3 s 讓機身坐穩
            self._update_torque_limits()
            d.ctrl[self.act_id] = np.concatenate([q_dock, [0.0, 0.0]])[[0, 1, 4, 2, 3, 5]]
            mujoco.mj_step(m, d)
        d.qvel[:] = 0
        self.spawn = np.array([x, y])
        self.dock_hold = int(self.rng.integers(75, 200)) if self.randomize else 100   # 1.5–4 s 原地起身
        self.cmd = np.zeros(2)

    # ---------------------------------------------------------------- 指令
    def _sample_cmd(self):
        if getattr(self, "docked", False):
            if self.t < self.dock_hold:
                self.cmd = np.zeros(2)
            else:
                self.cmd = np.array([self.rng.uniform(0.3, 0.6) if self.randomize else 0.5, 0.0])
            return
        if getattr(self, "row", None) in STAIR_ROWS and self.fixed_cmd is None:
            lo, hi = STAIR_VX[self.row]                         # 樓梯: 直直往前 (10 % 停在樓梯上穩住)
            stop = self.rng.random() < 0.1
            self.cmd = np.array([0.0 if stop else self.rng.uniform(lo, hi), self.rng.uniform(-0.1, 0.1)])
            return
        super()._sample_cmd()

    def _edge_ahead(self):
        """前方踢面偵測 (模擬台階偵測器): 回傳跳躍高度或 None"""
        if self.cmd[0] < 0.2:
            return None
        R = self._heading_vel()[4]
        yaw = math.atan2(R[1, 0], R[0, 0])
        c, s = math.cos(yaw), math.sin(yaw)
        xw = np.mean([self.d.xpos[b][:2] for b in self.wheel_body], 0)
        z0 = self.T.height(*xw)
        gap = self.trig_dist()                 # 輪心預計落地時的位置
        z1 = self.T.height(xw[0] + c * gap, xw[1] + s * gap)
        z2 = self.T.height(xw[0] + c * (gap + 0.1), xw[1] + s * (gap + 0.1))
        if z2 - z1 > EDGE_RISE or z1 - z0 > EDGE_RISE:
            return float(np.clip(max(z2, z1) - z0 + je.STEP_MARGIN, je.H_CMD_MIN, 0.15))
        return None

    # ---------------------------------------------------------------- step
    def step(self, action):
        if self.docked and self.t == self.dock_hold:
            self._sample_cmd()
        if self.auto_jump and self.j_t < 0 and not self.docked and self.trigger_fn is None and self.row not in STAIR_ROWS:
            h = self._edge_ahead()
            if h is not None:
                self.trigger_fn = lambda e, h=h: h          # 由父類別在這一步觸發
                obs, r, te, tr_, info = super().step(action)
                self.trigger_fn = None
                return self._finish(obs, r, te, tr_, info)
        return self._finish(*super().step(action))

    def _stair_reward(self, info):
        """樓梯模式額外獎勵: 兩輪同步、正對、每級穩住、不飛; 下樓梯再加姿態 / 輪力 (平衡為主)"""
        d = self.d
        q, _, wv = self._motor_state()
        _, _, vz, wz, R = self._heading_vel()
        g = R.T @ np.array([0.0, 0.0, -1.0])
        rew = dict(
            st_sym=-W_STAIR_SYM * float((q[0] - q[2]) ** 2 + (q[1] - q[3]) ** 2 + ((wv[0] - wv[1]) / 10.0) ** 2),
            st_yaw=-W_STAIR_YAW * float(wz - self.cmd[1]) ** 2,
            st_stab=-W_STAIR_STAB * float(d.qvel[4] ** 2 + vz ** 2),
            st_air=-W_STAIR_AIR * float(self._airborne()),
        )
        if self.row == "stairs_down":
            fn = np.asarray(info.get("wheel_fn", np.zeros(2)))
            rew["st_pitch"] = -W_DOWN_PITCH * float(g[0] ** 2)
            rew["st_load"] = -W_DOWN_LOAD * be.W_WHEEL_LOAD * float(np.sum((np.maximum(fn - be.WHEEL_FN_RATED, 0.0) / 100.0) ** 2))
        info["stair_rew"] = rew
        return float(sum(rew.values()))

    def _finish(self, obs, r, te, trunc, info):
        d = self.d
        x, y = d.qpos[0], d.qpos[1]
        out = not (0.3 < x < self.T.size[0] - 0.3 and 0.3 < y < self.T.size[1] - 0.3)
        if out and not te:
            trunc = True
        if self.docked and self.t < self.dock_hold + 50:
            # 站架起步: 起身階段放寬速度追蹤 (指令 0, 但起身時機身會前後晃), 給起身進度獎勵
            hb = self._base_h()
            r += 1.0 * float(np.clip((hb - BASE_ON_SADDLE) / (be.H_NOM - BASE_ON_SADDLE), 0, 1))
        if self.row in STAIR_ROWS and not te:
            r += self._stair_reward(info)
        info["terrain"] = (self.row, self.lvl_now)
        if (te or trunc) and "episode_stats" in info:
            moved = float(np.linalg.norm(d.qpos[:2] - self.spawn))
            info["episode_stats"]["row"] = self.row
            info["episode_stats"]["level"] = self.lvl_now
            info["episode_stats"]["moved"] = moved
            if self.row in self.level and self.fixed_level is None:
                if te:
                    self.level[self.row] = max(0, self.level[self.row] - 1)
                elif moved > 2.0:
                    self.level[self.row] = min(tr.N_LEVEL - 1, self.level[self.row] + 1)
            info["episode_stats"]["levels"] = dict(self.level)
        if out and (te or trunc) and "episode_stats" not in info:
            info["episode_stats"] = dict(i_leg_peak=self.stats["i_leg_peak"].copy(),
                                         i_leg_mean=self.stats["i_leg_sum"] / max(1, self.stats["n"]),
                                         steps=self.t, fell=bool(te), row=self.row, level=self.lvl_now,
                                         jumps=len(self.jump_log), jump_err=float("nan"),
                                         fn_peak=self.stats["fn_peak"], fn_over=self.stats["fn_over"])
        return obs, r, te, trunc, info


if __name__ == "__main__":
    import time
    t = time.time()
    env = TerrainEnv(seed=0, p_dock=0.3)
    print("init s", round(time.time() - t, 2), "ngeom", env.m.ngeom, "obs", env.observation_space.shape)
    for ep in range(6):
        o, _ = env.reset()
        z = env.d.qpos[2] - env.ground_z(*env.d.qpos[:2])
        print(f"ep{ep}: row {env.row} lvl {env.lvl_now} docked {env.docked} base h {z:.3f} xy {env.d.qpos[:2].round(2)}")
        for k in range(100):
            o, r, te, trn, info = env.step(np.zeros(6))
            if te or trn:
                print("   end", k, "fell" if te else "trunc")
                break
    t = time.time()
    for k in range(500):
        o, r, te, trn, info = env.step(np.zeros(6))
        if te or trn:
            env.reset()
    print("ms/step", (time.time() - t) / 500 * 1e3)
