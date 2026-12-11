"""模擬遙控: 鍵盤 (或搖桿) → (前, 側, 旋轉) → cmd_interface.CmdMapper → 策略 → MuJoCo 視窗。

    python teleop_sim.py                                   # 平地, 預設策略 runs/rl_v2_jump
    python teleop_sim.py --model runs/rl_v3_terrain/model_last.zip --terrain
    python teleop_sim.py --mode robot                      # 平移向量以車頭為準 (預設 field = 以起始朝向為準)

鍵盤 (MuJoCo 視窗要在前景; 按一下加一格, 不用按住):
    W / S  前 / 後 +0.1 m/s        A / D  左 / 右 +0.1 m/s (側向: 車頭會自己轉過去)
    Q / E  左轉 / 右轉 +0.25 rad/s  空白鍵 全部歸零       J  跳 (跳躍策略才有用, 高度 = --jump-h)
搖桿 (有裝 pygame 且接上手把時自動使用): 左搖桿 = 前 / 側, 右搖桿左右 = 旋轉, A 鍵 = 跳
"""
import argparse
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cmd_interface import CmdMapper, VX_MAX, WZ_MAX  # noqa: E402

KEYS = {87: ("vx", 0.1), 83: ("vx", -0.1), 65: ("vy", 0.1), 68: ("vy", -0.1), 81: ("wz", 0.25), 69: ("wz", -0.25)}


def gamepad():
    try:
        import pygame
        pygame.init()
        pygame.joystick.init()
        if pygame.joystick.get_count() == 0:
            return None
        js = pygame.joystick.Joystick(0)
        js.init()
        print("搖桿:", js.get_name())
        return pygame, js
    except Exception:                       # noqa: BLE001  沒裝 pygame → 只用鍵盤
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "runs", "rl_v2_jump", "model_last.zip"))
    ap.add_argument("--mode", default="field", choices=["field", "robot"])
    ap.add_argument("--terrain", action="store_true", help="地形場 (TerrainEnv) 而不是平地")
    ap.add_argument("--jump-h", type=float, default=0.08)
    a = ap.parse_args()
    import mujoco
    import mujoco.viewer
    import bench
    import biped_env as be
    import jump_env as je
    hw_kw = {k: v for k, v in je.env_kw_from_cfg(be.load_cfg(os.path.dirname(os.path.abspath(a.model)))).items()
             if k in ("vimp", "knee_spring")}          # 動作空間 / 硬體選配跟模型一致
    if a.terrain:
        from terrain_env import TerrainEnv
        env = TerrainEnv(seed=0, push=False, randomize=False, visual=True, auto_jump=True, jump_rate=0.0, **hw_kw)
    else:
        env = je.JumpEnv(seed=0, push=False, randomize=False, visual=True, inplace=False, **hw_kw)
    obs, _ = env.reset(seed=0)
    ctrl = bench.RLCtrl(a.model)
    ctrl.reset(env)
    mapper = CmdMapper(a.mode)
    st = dict(vx=0.0, vy=0.0, wz=0.0, jump=False)

    def on_key(k):
        if k in KEYS:
            n, dv = KEYS[k]
            lim = WZ_MAX if n == "wz" else VX_MAX
            st[n] = float(np.clip(round(st[n] + dv, 2), -lim, lim))
        elif k == 32:
            st.update(vx=0.0, vy=0.0, wz=0.0)
        elif k == 74:
            st["jump"] = True
        print(f"\r指令  前 {st['vx']:+.1f}  側 {st['vy']:+.1f}  旋轉 {st['wz']:+.2f}      ", end="", flush=True)

    pad = gamepad()
    print(__doc__.split("鍵盤")[1])
    with mujoco.viewer.launch_passive(env.m, env.d, key_callback=on_key) as v:
        while v.is_running():
            t0 = time.time()
            if pad:
                pg, js = pad
                pg.event.pump()
                ax = [js.get_axis(i) for i in range(min(4, js.get_numaxes()))] + [0.0] * 4
                dz = lambda x: 0.0 if abs(x) < 0.1 else x          # noqa: E731
                st.update(vx=-dz(ax[1]) * VX_MAX, vy=-dz(ax[0]) * VX_MAX, wz=-dz(ax[2]) * WZ_MAX)
                st["jump"] |= bool(js.get_numbuttons() and js.get_button(0))
            R = env._heading_vel()[4]
            cmd = mapper(st["vx"], st["vy"], st["wz"], math.atan2(R[1, 0], R[0, 0]))
            env.fixed_cmd, env.cmd = cmd, np.array(cmd)
            if st["jump"] and getattr(env, "j_t", 0) < 0:
                env.trigger_fn = lambda e, h=a.jump_h: (setattr(e, "trigger_fn", None), h)[1]
                st["jump"] = False
            obs, r, te, tr, info = env.step(ctrl.act(obs))
            if te:
                print("\n跌倒 → 重置")
                obs, _ = env.reset()
                ctrl.reset(env)
                mapper.reset(0.0)
            v.cam.lookat[:] = env.d.qpos[:3]
            v.sync()
            time.sleep(max(0.0, 0.02 - (time.time() - t0)))        # 50 Hz 即時


if __name__ == "__main__":
    main()
