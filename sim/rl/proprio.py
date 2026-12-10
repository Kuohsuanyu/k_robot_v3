"""盲走策略的「架構升級」包裝層 (參考開源輪腿專案, 見 docs/04_開源參考與改進.md)

    觀測 = [環境原觀測 (26 / 28 維) | 過去 K−1 幀本體感測 (每幀 22 維) | 特權資訊 19 維]
             └──────── actor 看得到 ────────────────────────┘   └ 只有 critic 看得到 ┘

1. 歷史觀測 (Wheel-Legged-Gym 5 幀、Tron1 10 幀、RAIWAY 20 幀): 單一幀看不出「輪子撞到踢面」「打滑」
   「被往後推」的差別, 有歷史才分辨得出 → 盲走上台階的關鍵。
2. 非對稱 actor-critic (三個專案都用): critic 拿到真實速度、離地高度、輪子接觸力、摩擦、負重…
   → 價值估計準很多, 策略梯度雜訊小; actor 仍然只用實機拿得到的感測, 部署時特權欄位填 0 (被遮罩)。
3. 額外 domain randomization (CTBC / Tron1 範圍): 質心偏移、轉動慣量、關節零點誤差、致動延遲、IMU 偏移。
4. 額外獎勵: 輪子打滑懲罰 (RAIWAY foot slip −0.5)。

用法 (train.py 讀 env_cfg 的 "hist" / "priv" 自動套用):
    python train.py --task terrain --hist 10 --priv --resume runs/rl_v2_jump/model_last.zip ...
"""
import math

import gymnasium as gym
import mujoco
import numpy as np
import torch
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, FlattenExtractor

N_PROP = 22          # 每幀本體感測: 重力 3 + 陀螺 3 + 腿角 4 + 腿速 4 + 輪速 2 + 上一個動作 6
N_PRIV = 19
W_SLIP = 0.5


class HistBuilder:
    """把每步的環境觀測接上過去 K−1 幀的本體感測 (實機與模擬共用, bench / 部署也用這個)"""

    def __init__(self, k):
        self.k = int(k)
        self.buf = None

    def reset(self):
        self.buf = None

    def __call__(self, obs):
        obs = np.asarray(obs, np.float32)
        if self.k <= 1:
            return obs
        p = obs[:N_PROP]
        if self.buf is None:
            self.buf = [p.copy() for _ in range(self.k - 1)]
        out = np.concatenate([obs] + self.buf[::-1])          # 最近的在前
        self.buf.pop(0)
        self.buf.append(p.copy())
        return out


def obs_dims(n_base, k, priv):
    n_actor = n_base + (max(k, 1) - 1) * N_PROP
    return n_actor, n_actor + (N_PRIV if priv else 0)


class ProprioWrapper(gym.Wrapper):
    def __init__(self, env, hist=1, priv=False, extra_dr=True, slip=True):
        super().__init__(env)
        e = self.env.unwrapped
        self.hb = HistBuilder(hist)
        self.priv, self.extra_dr, self.slip = priv, extra_dr, slip
        n0 = e.observation_space.shape[0]
        self.n_actor, n = obs_dims(n0, hist, priv)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n,), np.float32)
        m = e.m
        self.base = m.body("base_link").id
        self.wheels = [m.body("wheel_L").id, m.body("wheel_R").id]
        self.wgeoms = [{g for g in range(m.ngeom) if m.geom_bodyid[g] == b} for b in self.wheels]
        self.r_wheel = max(float(m.geom_size[g, 0]) for g in self.wgeoms[0] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER)
        self.ipos0 = m.body_ipos[self.base].copy()
        self.inertia0 = m.body_inertia[self.base].copy()
        self.q0_nom = None
        self._f6 = np.zeros(6)

    # ------------------------------------------------------------ 隨機化
    def _randomize(self):
        e = self.env.unwrapped
        if not (self.extra_dr and e.randomize):
            return
        rng, m = e.rng, e.m
        m.body_ipos[self.base] = self.ipos0 + rng.uniform([-0.03, -0.02, -0.03], [0.03, 0.02, 0.03])
        m.body_inertia[self.base] = self.inertia0 * rng.uniform(0.8, 1.2, 3)
        # 關節零點誤差 ±0.05 rad: 量到的角度與送出的目標都在「有誤差的編碼器座標」裡
        e.q0 = self.q0_nom - rng.uniform(-0.05, 0.05, 4)
        if not e.hard:
            e.delay_sub = int(rng.integers(0, 6))            # 0–10 ms
            e.imu_bias = rng.uniform(-0.02, 0.02)            # ±1.2°

    def reset(self, **kw):
        e = self.env.unwrapped
        if self.q0_nom is None:
            self.q0_nom = e.q0.copy()
        e.q0 = self.q0_nom.copy()
        obs, info = self.env.reset(**kw)
        self._randomize()
        if self.extra_dr and e.randomize:
            mujoco.mj_forward(e.m, e.d)
            obs = e._obs()
        self.hb.reset()
        return self._out(obs), info

    # ------------------------------------------------------------ 特權資訊
    def _wheel_contacts(self):
        """每個輪子: (法向力, 水平力, 接觸點水平滑動速度, 接觸摩擦係數)"""
        e = self.env.unwrapped
        m, d = e.m, e.d
        res = np.zeros((2, 4))
        for i in range(d.ncon):
            c = d.contact[i]
            for k in (0, 1):
                if c.geom1 in self.wgeoms[k] or c.geom2 in self.wgeoms[k]:
                    mujoco.mj_contactForce(m, d, i, self._f6)
                    F = c.frame.reshape(3, 3).T @ self._f6[:3]          # 世界座標
                    res[k, 0] += abs(F[2])
                    res[k, 1] += math.hypot(F[0], F[1])
                    v6 = np.zeros(6)
                    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.wheels[k], v6, 0)
                    vp = v6[3:] + np.cross(v6[:3], c.pos - d.xpos[self.wheels[k]])
                    res[k, 2] = max(res[k, 2], math.hypot(vp[0], vp[1]))
                    res[k, 3] = c.friction[0]
        return res

    def _privileged(self, wc):
        e = self.env.unwrapped
        d = e.d
        R = e._heading_vel()[4]
        vb = R.T @ d.qvel[:3]
        gz = e.ground_z(*d.qpos[:2]) if e.feat else 0.0
        clr = [d.xpos[b][2] - self.r_wheel - (e.ground_z(*d.xpos[b][:2]) if e.feat else 0.0) for b in self.wheels]
        mu = float(wc[:, 3].max()) if wc[:, 3].max() > 0 else float(e.m.geom_friction[e.floor, 0])
        F = np.zeros(3)
        for t0, t1, Fv, dz in e.force_sched:
            if t0 <= e.t < t1:
                F += np.asarray(Fv, float)
        return np.concatenate([vb, [d.qpos[2] - gz], clr, wc[:, 0] / 300.0, wc[:, 1] / 300.0,
                               [mu, e.m.body_mass[self.base] - e.base_mass0, e.kp / 1e3, e.tscale,
                                e.delay_sub / 5.0, e.imu_bias * 10], F / 100.0]).astype(np.float32)

    def _out(self, obs, wc=None):
        o = self.hb(obs)
        if self.priv:
            o = np.concatenate([o, self._privileged(wc if wc is not None else self._wheel_contacts())])
        return o

    def step(self, action):
        obs, r, te, tr, info = self.env.step(action)
        wc = self._wheel_contacts() if (self.priv or self.slip) else None
        if self.slip:
            pen = -W_SLIP * float(np.sum(wc[:, 2] * (wc[:, 0] > 1.0)))
            info.setdefault("rew", {})["slip"] = pen
            r += pen
        return self._out(obs, wc), r, te, tr, info


# ---------------------------------------------------------------- 非對稱策略
class MaskExtractor(BaseFeaturesExtractor):
    """actor 用: 特權欄位乘 0 (維度不變, 讓 actor / critic 共用同一個 MlpExtractor 結構)"""

    def __init__(self, observation_space, n_actor):
        n = int(np.prod(observation_space.shape))
        super().__init__(observation_space, features_dim=n)
        mask = torch.zeros(n)
        mask[:n_actor] = 1.0
        self.register_buffer("mask", mask)

    def forward(self, obs):
        return obs.flatten(1) * self.mask


class AsymPolicy(ActorCriticPolicy):
    """actor 看 [觀測 + 歷史], critic 另外看特權資訊 (share_features_extractor=False)"""

    def __init__(self, *args, n_actor=None, **kw):
        self._n_actor = n_actor
        self._n_made = 0
        kw["share_features_extractor"] = False
        super().__init__(*args, **kw)

    def make_features_extractor(self):
        self._n_made += 1
        if self._n_made == 1 and self._n_actor is not None:          # 第一個 = actor (pi), 第二個 = critic (vf)
            return MaskExtractor(self.observation_space, self._n_actor)
        return FlattenExtractor(self.observation_space)

    def _get_constructor_parameters(self):
        data = super()._get_constructor_parameters()
        data["n_actor"] = self._n_actor
        return data
