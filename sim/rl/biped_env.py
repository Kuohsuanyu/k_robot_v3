"""雙足輪式 v1 速度追蹤 RL 環境 (gymnasium, MuJoCo CPU)。

指令: vx (前 / 後, m/s) + 轉向角速度 wz (左 / 右轉, rad/s)。
動作 (6, 50 Hz):
  腿 = 髖馬達角、膝馬達角 (小腿絕對角) 的目標偏移 → MIT 模式 PD (馬達端 500 Hz)
  輪 = 輪速目標 → 速度環 (kp = 0, 只有 kd), 跟 RobStride MIT 模式可直接對應
扭力: 每 2 ms 依 RS04 / RS03 扭力-轉速曲線限制 (motor_model.py), 不會出現馬達做不到的扭力。
電流: 每步估算 6 顆相電流與左 / 右腿母線電流, 放在 info, 並以母線功率當作懲罰項。
觀測只用實機拿得到的量: IMU (重力方向、角速度)、關節角 / 角速度、輪速、上一個動作、指令。
沒有地形感知 (盲走): 地形 / 推擾都是擾動, 策略要靠本體感覺自己穩回來。

選項:
  terrain=True  場景加入障礙物池 (凸塊、平台 = 台階上 / 下、斜坡), 每回合隨機擺放, 並會搬到機器人附近
  hard=True     強化隨機化 (日常範圍): 推擾 (瞬間 ≤ 0.6 m/s + 持續 30–120 N)、放下 2–6 cm、負重 −2..+5 kg、
               致動延遲 0–10 ms、IMU 偏移
輪子負載: 每步量每輪法向力 (20 ms 平均), 超過 WHEEL_FN_RATED 扣分; info["wheel_fn"], episode_stats fn_peak / fn_over
測試掛勾 (bench.py 用): force_sched、delay_sub、imu_bias、set_obstacles()

選配 (預設關閉, 開了動作 / 觀測維度不同, 要從舊模型移植 train.py transplant):
  vimp=True         軟體避震 (變阻抗): 動作多 2 維 = 左 / 右腿 PD 剛性倍率 s (a = −1..0..1 → s = 0.25..1..2;
                    kd 跟著 √s 保持阻尼比)。RobStride MIT 模式每筆指令本來就帶 kp / kd, 實機可直接照做。
  knee_spring=[tau0, ref_deg, mass]  膝關節並聯扭簧 (hw.KNEE_SPRING_DEFAULT): 大腿–小腿之間, 標稱站姿出 tau0 N·m,
                    ref_deg 為零扭力角; 每腿大腿加 mass kg
"""
import math
import os
import sys

import gymnasium as gym
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "mujoco"))
from load_model import MESH, scene_xml  # noqa: E402
from wip_ctrl import leg_ik, set_pose  # noqa: E402

import motor_model as mm  # noqa: E402
import hw  # noqa: E402  硬體規格 / 安全限制單一來源

DT_PHYS = 0.002
DECIM = 10                      # 50 Hz 控制
H_NOM = 0.55                    # 標稱髖高 (m)
LEG_KP, LEG_KD = 400.0, 10.0    # 腿 PD (K-Scale K-Bot RS04: kp 150, kd 8.7–24.7; 本機較重, 腿負載大)
WHEEL_KD = 4.0                  # 輪速環 N·m / (rad/s)
A_LEG, A_WHEEL = 0.5, 12.0      # 動作尺度: 腿 ±0.5 rad, 輪 ±12 rad/s (≈ ±3 m/s)
VX_MAX, WZ_MAX = 1.0, 1.5
VIMP_LO, VIMP_HI = 0.25, 2.0    # 變阻抗剛性倍率範圍 (腿 kp 100–800 N·m/rad)
EP_LEN = 1000                   # 20 s
CMD_PERIOD = 250                # 每 5 s 換指令
# 追蹤獎勵寬度 σ² (第一階段 0.08 / 0.15 太寬: 0.2 m/s 誤差仍拿 60% 分, 策略變懶、靜止會漂;
# 第二階段收緊到 0.025 / 0.06)
SIG_VX, SIG_WZ = 0.025, 0.06
# 電流峰值 / 平滑懲罰 (實驗 exp_peak_penalty 起加入; rl_v1_walk 訓練時 W_IPEAK = W_DTAU = 0, 平滑權重 0.02 / 0.01)
I_PEAK_SOFT = 10.0              # A, 每腿母線電流 (2 ms 峰值) 超過這個值才開始罰, 留餘裕給 15 A 保險絲
W_IPEAK = 0.01                  # 每 A² (超出部分)
W_DTAU = 1e-4                   # 扭力變化率 (N·m / 20 ms)²
W_ACT_RATE, W_ACT_ACC = 0.1, 0.05
X_ERR_MAX = 0.10                # 速度誤差積分 (位置誤差) 上限 m, 與 LQR 示範控制器相同

# ---- 日常使用的設計負載 (2026-12-10 使用者要求下修: 原本推 300 N / 落下 60 cm / 跳躍落地 ≈ 180 kg 單輪太大,
#      20" 自行車前輪 (充氣內胎、輻條) 承受不住, 日常也不會遇到)。與馬達「平常額定內、峰值 ≤ 80 %」同一個精神:
WHEEL_FN_RATED = hw.WHEEL_FN_RATED  # 500 N, 單輪法向力平常上限 (靜止每輪 ≈ 155 N 的 3 倍)
WHEEL_FN_PEAK = hw.WHEEL_FN_PEAK    # 1000 N, 單輪短時峰值 (≈ 100 kg); 量測用 20 ms 平均, 不算 2 ms 接觸求解尖峰
W_WHEEL_LOAD = 0.05             # 超過 WHEEL_FN_RATED 的懲罰: −W·((F − 額定) / 100 N)²
PUSH_DAILY_N = 120.0            # 訓練推擾上限 N (0.1–0.4 s); 一般隨機化的 ±0.6 m/s 速度擾動 ≈ 100 N × 0.2 s

# 障礙物池 (terrain=True): 名稱前綴, 數量, 尺寸
N_BUMP, N_PLAT, N_RAMP = 6, 4, 2
BUMP_R, BUMP_L = 0.05, 1.0                  # 凸塊 = 橫躺膠囊 (半徑, 半長), 埋進地面調高度
PLAT_HX, PLAT_HZ = 0.8, 0.1                 # 平台 = 1.6 m 方塊, 調 z 決定台階高度
RAMP_HX, RAMP_HY, RAMP_HZ = 3.0, 1.0, 0.05  # 斜坡板 6 m 長


def load_cfg(run_dir):
    """讀 runs/<name>/env_cfg.json (訓練時的環境設定, 例如 a_wheel); 沒有就用預設"""
    import json
    p = os.path.join(run_dir, "env_cfg.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _qaxis(axis, ang):
    s = math.sin(ang / 2)
    return np.array([math.cos(ang / 2), *(np.asarray(axis, float) * s)])


def _load(visual, terrain, hook=None):
    """hook(xml) -> xml: 子類別注入額外場景 (高度場地形、停靠站架…)"""
    xml = scene_xml(visual)
    if terrain:
        g = []
        rg = 'rgba="0.45 0.47 0.52 1" friction="1.0 0.02 0.002" mass="0.001"'   # mocap 障礙物: 質量不影響動力學, 但會被 LQR 增益排程算進總質量
        # 每個障礙物放在 mocap body 裡: MuJoCo 執行期不會更新世界本體靜態幾何的旋轉, mocap 可以
        for i in range(N_BUMP):
            g.append(f'<body name="obs_bump{i}" mocap="true" pos="0 {i} -2"><geom name="obs_bump{i}" type="capsule" '
                     f'size="{BUMP_R} {BUMP_L}" {rg}/></body>')
        for i in range(N_PLAT):
            g.append(f'<body name="obs_plat{i}" mocap="true" pos="3 {i * 3} -2"><geom name="obs_plat{i}" type="box" '
                     f'size="{PLAT_HX} {PLAT_HX} {PLAT_HZ}" {rg}/></body>')
        for i in range(N_RAMP):
            g.append(f'<body name="obs_ramp{i}" mocap="true" pos="-8 {i * 3} -2"><geom name="obs_ramp{i}" type="box" '
                     f'size="{RAMP_HX} {RAMP_HY} {RAMP_HZ}" {rg}/></body>')
        xml = xml.replace("</worldbody>", "\n".join("    " + e for e in g) + "\n  </worldbody>", 1)
    if hook is not None:
        xml = hook(xml)
    assets = {}
    if visual:
        import re
        for fn in set(re.findall(r'file="([^"]+\.stl)"', xml)):
            assets[fn] = open(os.path.join(MESH, fn), "rb").read()
    return mujoco.MjModel.from_xml_string(xml, assets)


def _quat_rot(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class BipedWheelEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, seed=None, randomize=True, cmd=None, push=True, visual=False, terrain=False, hard=False,
                 a_wheel=A_WHEEL, scene_hook=None, vimp=False, knee_spring=None):
        self.m = _load(visual, terrain, scene_hook)
        self.vimp = bool(vimp)
        self.knee_spring = list(knee_spring) if knee_spring else None
        self.kp_scale = np.ones(2)   # 變阻抗: 目前左 / 右腿剛性倍率
        self.a_wheel = a_wheel       # 輪動作尺度 rad/s (v2/v3 = 12; v4 起 24, 輪扭力才用得到 RS03 的 60 N·m)
        self.terrain, self.hard = terrain, hard
        # 測試掛勾
        self.force_sched = []        # [(t0 步, t1 步, F 世界座標 (3,), 作用點高於機身重心 m)]
        self.delay_sub = 0           # 致動延遲 (2 ms 子步數)
        self.imu_bias = 0.0          # IMU 俯仰偏移 (rad)
        self.peak_frac = 1.0         # 峰值扭力使用比例 (跳躍環境 0.8)
        self.wheel_unclipped = False # True: 輪動作不截斷在 ±1 (= 扭力模式, 只受馬達扭力-轉速曲線限制; LQR 測試用)
        self.feat = []               # 目前障礙物擺放 (給地面高度計算)
        self.lvl = 0.5               # 地形難度 0–1 (每回合隨機)
        self.m.opt.timestep = DT_PHYS
        self.d = mujoco.MjData(self.m)
        self.randomize, self.fixed_cmd, self.push = randomize, cmd, push
        self.rng = np.random.default_rng(seed)
        m = self.m
        self.act_id = [m.actuator(n).id for n in ("hip_L", "knee_L", "wheel_L", "hip_R", "knee_R", "wheel_R")]
        self.qa = {n: m.jnt_qposadr[m.joint(n).id] for n in ("hip_L", "knee_L", "wheel_L", "hip_R", "knee_R", "wheel_R")}
        self.va = {n: m.jnt_dofadr[m.joint(n).id] for n in ("hip_L", "knee_L", "wheel_L", "hip_R", "knee_R", "wheel_R")}
        J = ("hip_L", "knee_L", "wheel_L", "hip_R", "knee_R", "wheel_R")
        self.qi = np.array([self.qa[n] for n in J])
        self.vi = np.array([self.va[n] for n in J])
        self.floor = m.geom("floor").id
        self.base_id = m.body("base_link").id
        self.obs_geoms = {}
        if terrain:
            for k, n in (("bump", N_BUMP), ("plat", N_PLAT), ("ramp", N_RAMP)):
                self.obs_geoms[k] = [m.geom(f"obs_{k}{i}").id for i in range(n)]
        self.mocap = {g: m.body_mocapid[m.geom_bodyid[g]] for v in self.obs_geoms.values() for g in v}
        self.ground_geoms = {self.floor} | {g for v in self.obs_geoms.values() for g in v}
        wheel_bodies = {m.body("wheel_L").id, m.body("wheel_R").id}
        self.wheel_geom_side = {g: (0 if m.geom_bodyid[g] == m.body("wheel_L").id else 1)
                                for g in range(m.ngeom) if m.geom_bodyid[g] in wheel_bodies}
        self._f6 = np.zeros(6)
        self.bad_geoms = {g for g in range(m.ngeom) if g != self.floor and m.geom_bodyid[g] not in wheel_bodies}
        self.gyro_adr = m.sensor_adr[m.sensor("imu_gyro").id]
        self.base_mass0 = m.body_mass[m.body("base_link").id]
        self.floor_fric0 = m.geom_friction[self.floor].copy()
        if self.knee_spring and len(self.knee_spring) > 2 and self.knee_spring[2]:
            for side in ("L", "R"):                  # 彈簧附加質量先加 (站姿輪位要算進重心)
                m.body_mass[m.body("thigh_" + side).id] += self.knee_spring[2]
        # 標稱站姿: 輪軸放在重心正下方 (跟 LQR 輪位排程同一個做法)
        xw = 0.0
        for _ in range(6):
            set_pose(m, self.d, x=-50.0, h=H_NOM, xw=xw)
            axle = 0.5 * (self.d.xpos[m.body("wheel_L").id] + self.d.xpos[m.body("wheel_R").id])
            xw += self.d.subtree_com[1][0] - axle[0]
        self.xw0 = xw
        hip, knee = leg_ik(H_NOM, xw)
        self.q0 = np.array([hip, hip + knee, hip, hip + knee])     # 髖馬達角, 膝馬達角 (左, 右)
        self.leg_act = [self.act_id[i] for i in (0, 1, 3, 4)]
        if self.knee_spring:
            self._apply_knee_spring(knee)
        # 觀測: 重力投影3 + 陀螺3 + 腿角4 + 腿速4 + 輪速2 + 上次動作6 + 指令2 + 前進速度估計1 + 速度誤差積分1
        # (後兩項實機可由輪速里程計 + IMU 算出; 沒有它們策略無法消除穩態速度誤差, 靜止會漂)
        nobs = 3 + 3 + 4 + 4 + 2 + 6 + 2 + 2
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (nobs,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (8 if self.vimp else 6,), np.float32)

    def _apply_knee_spring(self, knee_nom):
        """膝關節並聯扭簧: MuJoCo 關節彈簧 τ = −k (q − ref), 在標稱膝角 knee_nom (rad) 出 tau0"""
        import hw
        tau0, ref_deg = self.knee_spring[0], self.knee_spring[1]
        k = hw.knee_spring_k(tau0, ref_deg, math.degrees(knee_nom))
        m = self.m
        for side in ("L", "R"):
            j = m.joint("knee_" + side).id
            m.jnt_stiffness[j] = k
            m.qpos_spring[m.jnt_qposadr[j]] = math.radians(ref_deg)
        self.knee_spring_k = k
    # ------------------------------------------------------------------ 狀態
    def _motor_state(self):
        qj = self.d.qpos[self.qi]
        vj = self.d.qvel[self.vi]
        q = np.array([qj[0], qj[0] + qj[1], qj[3], qj[3] + qj[4]])
        v = np.array([vj[0], vj[0] + vj[1], vj[3], vj[3] + vj[4]])
        return q, v, vj[[2, 5]]

    def _obs(self):
        d = self.d
        R = _quat_rot(d.qpos[3:7])
        g = R.T @ np.array([0.0, 0.0, -1.0])
        if self.imu_bias:
            cb, sb = math.cos(self.imu_bias), math.sin(self.imu_bias)
            g = np.array([cb * g[0] + sb * g[2], g[1], -sb * g[0] + cb * g[2]])
        gyro = d.sensordata[self.gyro_adr:self.gyro_adr + 3].copy()
        q, v, wv = self._motor_state()
        vx = self._heading_vel()[0]
        o = np.concatenate([g, gyro * 0.25, (q - self.q0), v * 0.1, wv * 0.05, self.last_a[:6],
                            [self.cmd[0] / VX_MAX, self.cmd[1] / WZ_MAX, vx, self.x_err / X_ERR_MAX]])
        if self.randomize:
            noise = np.concatenate([np.full(3, 0.03), np.full(3, 0.05), np.full(4, 0.01), np.full(4, 0.05),
                                    np.full(2, 0.05), np.zeros(6), np.zeros(2), [0.05, 0.0]])
            o = o + noise * self.rng.standard_normal(o.shape)
        return o.astype(np.float32)

    def _wheel_normal(self):
        """每個輪子目前的接觸法向力 (N); 輪胎只跟地面 / 障礙物接觸"""
        d, f = self.d, np.zeros(2)
        for i in range(d.ncon):
            c = d.contact[i]
            k = self.wheel_geom_side.get(c.geom1, self.wheel_geom_side.get(c.geom2))
            if k is not None:
                mujoco.mj_contactForce(self.m, d, i, self._f6)
                f[k] += self._f6[0]
        return f

    def _heading_vel(self):
        d = self.d
        R = _quat_rot(d.qpos[3:7])
        yaw = math.atan2(R[1, 0], R[0, 0])
        fwd = np.array([math.cos(yaw), math.sin(yaw)])
        left = np.array([-math.sin(yaw), math.cos(yaw)])
        v = d.qvel[0:2]
        wz = (R @ d.qvel[3:6])[2]
        return float(v @ fwd), float(v @ left), float(d.qvel[2]), wz, R

    # ------------------------------------------------------------------ 控制
    def _set_gains(self):
        """把 MIT 模式 PD 寫進 MuJoCo 致動器 (力 = kp·(目標 − q) − kd·q̇), 每 2 ms 由 MuJoCo 內部計算。
        髖 = 關節; 膝 = tendon (髖 + 膝 = 膝馬達角); 輪 = 速度環 kd·(目標 − ω)。"""
        m = self.m
        for i, a in enumerate(self.act_id):
            m.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED
            m.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_AFFINE
            m.actuator_gainprm[a, :] = 0
            m.actuator_biasprm[a, :] = 0
            if i in (2, 5):
                kd = WHEEL_KD * self.kd_scale
                m.actuator_gainprm[a, 0] = kd
                m.actuator_biasprm[a, 2] = -kd
            else:
                m.actuator_gainprm[a, 0] = self.kp
                m.actuator_biasprm[a, 1] = -self.kp
                m.actuator_biasprm[a, 2] = -self.kd
            m.actuator_ctrllimited[a] = 0
            m.actuator_forcelimited[a] = 1

    def _update_torque_limits(self):
        """依目前轉速更新扭力上限 (RS04 / RS03 扭力-轉速曲線), 每 20 ms 一次"""
        w = self.d.actuator_velocity[self.act_id]
        lim = mm.clip_torque(np.full(6, 1e3) * np.sign(w + 1e-9), w, self.tscale, self.peak_frac)
        lim = np.abs(lim)
        self.m.actuator_forcerange[self.act_id, 0] = -lim
        self.m.actuator_forcerange[self.act_id, 1] = lim

    def _sample_cmd(self):
        if self.fixed_cmd is not None:
            self.cmd = np.array(self.fixed_cmd, float)
            return
        r = self.rng.random()
        if r < 0.15:
            self.cmd = np.zeros(2)
        elif r < 0.35:      # 只前後
            self.cmd = np.array([self.rng.uniform(-VX_MAX, VX_MAX), 0.0])
        elif r < 0.5:       # 原地轉
            self.cmd = np.array([0.0, self.rng.uniform(-WZ_MAX, WZ_MAX)])
        else:
            self.cmd = np.array([self.rng.uniform(-VX_MAX, VX_MAX), self.rng.uniform(-WZ_MAX, WZ_MAX)])

    # ------------------------------------------------------------------ 障礙物
    def _hide_obstacles(self):
        for k, ids in self.obs_geoms.items():
            for j, g in enumerate(ids):
                self.d.mocap_pos[self.mocap[g]] = (50.0 + 5 * j, {"bump": 0, "plat": 10, "ramp": 20}[k], -3.0)
        self.feat = []

    def _place(self, kind, idx, x, y, yaw, val):
        """擺一個障礙物: bump / plat 的 val = 頂端高度 (m), ramp 的 val = 坡度 (rad), ramp 從 (x, y) 沿 yaw 方向往上"""
        mid = self.mocap[self.obs_geoms[kind][idx]]
        qy = _qaxis((0, 0, 1), yaw)
        c, s_ = math.cos(yaw), math.sin(yaw)
        if kind == "bump":
            self.d.mocap_pos[mid] = (x, y, val - BUMP_R)
            self.d.mocap_quat[mid] = _quat_mul(qy, _qaxis((1, 0, 0), math.pi / 2))
        elif kind == "plat":
            self.d.mocap_pos[mid] = (x, y, val - PLAT_HZ)
            self.d.mocap_quat[mid] = qy
        else:
            th = val
            top = RAMP_HX * np.array([math.cos(th), 0.0, math.sin(th)])
            cen = top - RAMP_HZ * np.array([-math.sin(th), 0.0, math.cos(th)])
            self.d.mocap_pos[mid] = (x + c * cen[0], y + s_ * cen[0], cen[2])
            self.d.mocap_quat[mid] = _quat_mul(qy, _qaxis((0, 1, 0), -th))
        self.feat = [f for f in self.feat if not (f["kind"] == kind and f["idx"] == idx)]
        self.feat.append(dict(kind=kind, idx=idx, x=x, y=y, yaw=yaw, val=val))

    def set_obstacles(self, items):
        """測試用: items = [(kind, x, y, yaw, val), ...]"""
        self._hide_obstacles()
        cnt = {"bump": 0, "plat": 0, "ramp": 0}
        for kind, x, y, yaw, val in items:
            self._place(kind, cnt[kind], x, y, yaw, val)
            cnt[kind] += 1
        mujoco.mj_forward(self.m, self.d)

    def ground_z(self, x, y):
        z = 0.0
        for f in self.feat:
            c, s_ = math.cos(f["yaw"]), math.sin(f["yaw"])
            dx, dy = x - f["x"], y - f["y"]
            lx, ly = c * dx + s_ * dy, -s_ * dx + c * dy
            if f["kind"] == "bump":
                if abs(lx) < BUMP_R and abs(ly) < BUMP_L:
                    z = max(z, f["val"] - BUMP_R + math.sqrt(BUMP_R ** 2 - lx ** 2))
            elif f["kind"] == "plat":
                if abs(lx) < PLAT_HX and abs(ly) < PLAT_HX:
                    z = max(z, f["val"])
            else:
                if 0 <= lx <= 2 * RAMP_HX * math.cos(f["val"]) and abs(ly) < RAMP_HY:
                    z = max(z, lx * math.tan(f["val"]))
        return z

    _RAD = {"bump": BUMP_L, "plat": PLAT_HX * 1.42, "ramp": 2 * RAMP_HX}

    def _random_feature(self, kind, idx, cx, cy):
        rng, lvl = self.rng, self.lvl
        r = rng.uniform(1.0, 3.0) + self._RAD[kind]
        a = rng.uniform(-math.pi, math.pi)
        x, y = cx + r * math.cos(a), cy + r * math.sin(a)
        if kind == "ramp":
            d0 = rng.uniform(1.0, 3.0)                      # 坡道起點離機器人 1–3 m, 沿 yaw 方向往外升
            yaw = a + rng.uniform(-0.5, 0.5)
            x, y = cx + d0 * math.cos(a), cy + d0 * math.sin(a)
            val = rng.uniform(0.0, math.radians(14) * lvl)
        elif kind == "bump":
            yaw = rng.uniform(-math.pi, math.pi)
            val = rng.uniform(0.01, 0.01 + 0.05 * lvl)
        else:
            yaw = rng.uniform(-math.pi, math.pi)
            val = rng.uniform(0.02, 0.02 + 0.13 * lvl)
        self._place(kind, idx, x, y, yaw, val)

    def _relocate(self):
        """把離機器人太遠的障礙物搬回附近 (不搬正在腳下的)"""
        bx, by = self.d.qpos[0], self.d.qpos[1]
        for f in list(self.feat):
            if math.hypot(f["x"] - bx, f["y"] - by) > self._RAD[f["kind"]] + 1.5:
                self._random_feature(f["kind"], f["idx"], bx, by)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        m, d, rng = self.m, self.d, self.rng
        if self.randomize:
            m.body_mass[m.body("base_link").id] = self.base_mass0 + (rng.uniform(-2.0, 5.0) if self.hard
                                                                     else rng.uniform(-2.0, 4.0))
            mu = rng.uniform(0.35, 1.25) if self.hard else rng.uniform(0.5, 1.25)
            for g in self.ground_geoms:
                m.geom_friction[g, 0] = mu
            self.force_sched = []
            if self.hard:
                self.delay_sub = int(rng.integers(0, 6))            # 0–10 ms 致動延遲
                self.imu_bias = rng.uniform(-0.035, 0.035)          # ±2° IMU 偏移
            self.kp = LEG_KP * rng.uniform(0.85, 1.15)
            self.kd = LEG_KD * rng.uniform(0.85, 1.15)
            self.kd_scale = rng.uniform(0.85, 1.15)
            self.tscale = rng.uniform(0.85, 1.0)
        else:
            m.body_mass[m.body("base_link").id] = self.base_mass0
            m.geom_friction[self.floor] = self.floor_fric0
            self.kp, self.kd, self.kd_scale, self.tscale = LEG_KP, LEG_KD, 1.0, 1.0
        self._set_gains()
        h = H_NOM + (rng.uniform(-0.02, 0.02) if self.randomize else 0.0)
        set_pose(m, d, h=h, xw=self.xw0)
        if self.terrain:
            self._hide_obstacles()
            if self.randomize and rng.random() > 0.2:
                self.lvl = rng.random()
                for k, ids in self.obs_geoms.items():
                    for i in range(len(ids)):
                        self._random_feature(k, i, 0.0, 0.0)
        if self.hard and self.randomize and rng.random() < 0.12:
            d.qpos[2] += rng.uniform(0.02, 0.06)                    # 落下起始 (放到地上的高度, 日常 ≤ 6 cm)
        if self.randomize:
            yaw = rng.uniform(-math.pi, math.pi)
            d.qpos[3:7] = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
            d.qvel[0:2] = rng.uniform(-0.2, 0.2, 2)
            d.qvel[4] = rng.uniform(-0.2, 0.2)
        mujoco.mj_forward(m, d)
        self.t = 0
        self.x_err = 0.0
        self.last_tau = np.zeros(6)
        self.last_a = np.zeros(self.action_space.shape[0])
        self.last_last_a = np.zeros(self.action_space.shape[0])
        self.kp_scale = np.ones(2)
        self.next_push = rng.integers(100, 250) if self.hard else rng.integers(200, 400)
        self._sample_cmd()
        self.stats = dict(i_leg_peak=np.zeros(2), i_leg_sum=np.zeros(2), n=0, fn_peak=0.0, fn_over=0)
        return self._obs(), {}

    def step(self, action):
        a_in = np.asarray(action, float)
        a = np.clip(a_in, -1, 1)
        if self.wheel_unclipped:
            a[[2, 5]] = np.clip(a_in[[2, 5]], -10, 10)
        target = np.concatenate([self.q0 + A_LEG * a[[0, 1, 3, 4]], self.a_wheel * a[[2, 5]]])
        m, d = self.m, self.d
        new_ctrl = target[[0, 1, 4, 2, 3, 5]]
        old_ctrl = d.ctrl[self.act_id].copy()
        self._update_torque_limits()
        if self.vimp:
            # 變阻抗: a = −1..0..1 → s = VIMP_LO..1..VIMP_HI (兩段指數, a = 0 時跟原本 PD 完全相同)
            av = a[6:8]
            s = np.where(av < 0, VIMP_LO ** (-av), VIMP_HI ** av)
            self.kp_scale = s
            for leg in (0, 1):
                for ai in self.leg_act[2 * leg:2 * leg + 2]:
                    m.actuator_gainprm[ai, 0] = self.kp * s[leg]
                    m.actuator_biasprm[ai, 1] = -self.kp * s[leg]
                    m.actuator_biasprm[ai, 2] = -self.kd * math.sqrt(s[leg])
        # 持續推力 (作用點在機身重心上方, 會同時產生力矩)
        d.xfrc_applied[self.base_id] = 0.0
        for t0, t1, F, dz in self.force_sched:
            if t0 <= self.t < t1:
                F = np.asarray(F, float)
                d.xfrc_applied[self.base_id, :3] += F
                d.xfrc_applied[self.base_id, 3:] += np.cross([0.0, 0.0, dz], F)
        TAU = np.empty((DECIM, 6))
        W = np.empty((DECIM, 6))
        fn = np.zeros(2)
        ids = self.act_id
        for k in range(DECIM):
            d.ctrl[self.act_id] = old_ctrl if k < self.delay_sub else new_ctrl      # 致動延遲
            mujoco.mj_step(m, d)
            TAU[k] = d.actuator_force[ids]
            W[k] = d.actuator_velocity[ids]
            fn += self._wheel_normal()
        fn /= DECIM                                  # 每輪法向力 20 ms 平均 (N)
        self.wheel_fn = fn
        P = mm.bus_power(TAU, W)                     # (DECIM, 6) W
        ileg_t = np.stack([P[:, :3].sum(1), P[:, 3:].sum(1)], 1) / mm.V_BUS
        ileg_peak = ileg_t.max(0)
        tau_m = TAU.mean(0)
        p_bus = P.mean(0)
        i_leg = ileg_t.mean(0)

        # 推擾
        self.t += 1
        if self.push and self.randomize and self.t >= self.next_push:
            rng = self.rng
            if not self.hard:
                d.qvel[0:2] += rng.uniform(-0.6, 0.6, 2)
                self.next_push = self.t + rng.integers(200, 400)
            else:
                Rb = self._heading_vel()[4]
                R0 = math.atan2(Rb[1, 0], Rb[0, 0])
                fwd = np.array([math.cos(R0), math.sin(R0), 0.0])
                left = np.array([-math.sin(R0), math.cos(R0), 0.0])
                if rng.random() < 0.5:      # 瞬間推 (被碰一下, 日常 ≤ 0.6 m/s)
                    d.qvel[0:3] += rng.uniform(-0.6, 0.6) * fwd + rng.uniform(-0.2, 0.2) * left
                    d.qvel[5] += rng.uniform(-0.5, 0.5)
                else:                        # 持續推力 0.1–0.4 s, 30–120 N (PUSH_DAILY_N), 多半前後方向
                    ang = rng.normal(0, 0.3) + (0.0 if rng.random() < 0.5 else math.pi)
                    if rng.random() < 0.3:
                        ang = rng.choice([-1, 1]) * math.pi / 2
                    F = rng.uniform(30, PUSH_DAILY_N) * (math.cos(ang) * fwd + math.sin(ang) * left)
                    self.force_sched = [(self.t, self.t + int(rng.integers(5, 21)), F, rng.uniform(0.1, 0.4))]
                self.next_push = self.t + rng.integers(100, 250)
        if self.t % CMD_PERIOD == 0:
            self._sample_cmd()
            if self.terrain and self.randomize and self.feat:
                self._relocate()

        vx, vy, vz, wz, R = self._heading_vel()
        # 速度誤差積分 (= 位置誤差), 限幅 ±X_ERR_MAX
        self.x_err = float(np.clip(self.x_err + (vx - self.cmd[0]) * DT_PHYS * DECIM, -X_ERR_MAX, X_ERR_MAX))
        g = R.T @ np.array([0.0, 0.0, -1.0])
        q, v, wv = self._motor_state()
        h = d.qpos[2] - (self.ground_z(d.qpos[0], d.qpos[1]) if self.feat else 0.0)   # 相對腳下地面
        cvx, cwz = self.cmd
        rew = dict(
            track_vx=2.0 * math.exp(-(cvx - vx) ** 2 / SIG_VX),
            track_wz=1.0 * math.exp(-(cwz - wz) ** 2 / SIG_WZ),
            # 線性追蹤懲罰: exp 核在誤差 > 0.3 m/s 時已經 ≈ 0、沒有梯度, 策略會拿追蹤去換其他懲罰 (靜止漂 0.35 m/s)
            track_lin=-1.0 * abs(cvx - vx) - 0.5 * abs(cwz - wz),
            vy=-1.0 * vy ** 2,
            vz=-1.0 * vz ** 2,
            roll_rate=-0.05 * float(d.qvel[3] ** 2),
            roll=-10.0 * g[1] ** 2,
            pitch=-2.0 * g[0] ** 2,
            height=-30.0 * (h - H_NOM) ** 2,
            sym=-1.0 * ((q[0] - q[2]) ** 2 + (q[1] - q[3]) ** 2),
            pose=-0.2 * float(np.sum((q - self.q0) ** 2)),
            torque=-2e-5 * float(np.sum(tau_m ** 2)),
            power=-5e-4 * float(np.sum(np.maximum(p_bus, 0.0))),
            act_rate=-W_ACT_RATE * float(np.sum((a - self.last_a) ** 2)),
            act_acc=-W_ACT_ACC * float(np.sum((a - 2 * self.last_a + self.last_last_a) ** 2)),
            i_peak=-W_IPEAK * float(np.sum(np.maximum(ileg_peak - I_PEAK_SOFT, 0.0) ** 2)),
            dtau=-W_DTAU * float(np.sum((tau_m - self.last_tau) ** 2)),
            wheel_load=-W_WHEEL_LOAD * float(np.sum((np.maximum(fn - WHEEL_FN_RATED, 0.0) / 100.0) ** 2)),
            alive=0.5,
        )
        self.last_last_a = self.last_a
        self.last_a = a
        self.last_tau = tau_m

        # 終止: 機身 / 大腿 / 小腿碰地, 或姿態過大
        fell = h < 0.30 or abs(g[1]) > 0.7 or g[2] > -0.6
        for i in range(d.ncon):
            c = d.contact[i]
            if (c.geom1 in self.ground_geoms and c.geom2 in self.bad_geoms) or (c.geom2 in self.ground_geoms and c.geom1 in self.bad_geoms):
                fell = True
                break
        r = sum(rew.values())
        if fell:
            r -= 20.0
        trunc = self.t >= EP_LEN
        self.stats["i_leg_peak"] = np.maximum(self.stats["i_leg_peak"], ileg_peak)
        self.stats["i_leg_sum"] += i_leg
        self.stats["n"] += 1
        self.stats["fn_peak"] = max(self.stats["fn_peak"], float(fn.max()))
        self.stats["fn_over"] += int(fn.max() > WHEEL_FN_PEAK)
        info = dict(wheel_fn=fn, rew=rew, vx=vx, wz=wz, cmd=self.cmd.copy(), tau=tau_m, p_bus=p_bus, i_leg=i_leg,
                    i_leg_peak=ileg_peak, i_phase=np.abs(tau_m) / mm._KT, h=h, kp_scale=self.kp_scale.copy())
        if fell or trunc:
            info["episode_stats"] = dict(i_leg_peak=self.stats["i_leg_peak"].copy(),
                                         i_leg_mean=self.stats["i_leg_sum"] / max(1, self.stats["n"]),
                                         steps=self.t, fell=fell, fn_peak=self.stats["fn_peak"],
                                         fn_over=self.stats["fn_over"])
        return self._obs(), float(r), bool(fell), bool(trunc and not fell), info


if __name__ == "__main__":
    import time
    env = BipedWheelEnv(seed=0)
    o, _ = env.reset()
    print("obs", o.shape, "q0", env.q0.round(3), "xw0", round(env.xw0, 4))
    t = time.time()
    n = 0
    for i in range(2000):
        o, r, te, tr, info = env.step(np.zeros(6))
        n += 1
        if te or tr:
            print("ep end at", env.t, "fell" if te else "trunc", info["episode_stats"])
            env.reset()
    print("ms/step", (time.time() - t) / n * 1e3)
