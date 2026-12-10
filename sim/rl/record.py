"""錄一段策略行為給 Blender 渲染 (sim/blender/render_sim.py 的 scene="rl" 鏡頭)。

輸出 sim/mujoco/log/<name>.npz + .json (與 TrajLog 相同格式), meta 內含:
  - scene: 地形 / 跳躍 / 台階 / 站架
  - events: 跳躍事件 (觸發、頂點、落地時刻) → 鏡頭可以用 "apex0"、"land1" 這種名稱指定時間
  - terrain: 機器人經過範圍的高度場裁切 (另存 <name>_terrain.npz) + 摩擦方塊 + 站架位置
  - obstacles: 台階方塊 (jump 環境的 stairs)

    python record.py --ctrl runs/rl_v1_walk/model_last.zip --scene terrain --row gravel_m --level 3 --name rl_gravel
    python record.py --ctrl jump_expert --scene jump --name jump_demo              # 示範控制器
    python record.py --ctrl runs/rl_v2_jump/model_last.zip --scene jump --heights 0.04 0.08 0.12 --name rl_jump
    python record.py --ctrl runs/rl_v2_jump/model_last.zip --scene stairs --name rl_stairs
    python record.py --ctrl runs/rl_v4_dock/model_last.zip --scene dock --name rl_dock
    python record.py ... --video        # 另外輸出 MuJoCo 預覽 mp4 (runs/record/<name>.mp4)
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "mujoco"))

import bench                               # noqa: E402  (回合長度設無限, 錄影不會被 20 s 截斷)
import biped_env as be                     # noqa: E402
from wip_ctrl import TrajLog               # noqa: E402

LOG = os.path.normpath(os.path.join(HERE, "..", "mujoco", "log"))
MARGIN = 2.0                               # 地形裁切: 軌跡外擴 (m)


def make_env(a):
    if a.scene in ("terrain", "dock"):
        import terrain_env as te
        env = te.TerrainEnv(seed=a.seed, p_dock=1.0 if a.scene == "dock" else 0.0, visual=True,
                            push=False, randomize=False, jump_rate=0.0, terrain_seed=a.seed)
        opt = dict(dock=True, dock_idx=0) if a.scene == "dock" else dict(row=a.row, level=a.level)
        return env, opt
    import jump_env as je
    env = je.JumpEnv(seed=a.seed, stairs=1.0 if a.scene == "stairs" else 0.0, push=False, randomize=a.scene == "stairs",
                     visual=True)
    if a.scene == "jump":
        hs = list(a.heights)
        t_jump = [int(50 * (1.5 + 2.0 * k)) for k in range(len(hs))]      # 1.5 s 起, 每 2 s 跳一次
        env.trigger_fn = lambda e: hs[t_jump.index(e.t)] if e.t in t_jump else None
    return env, {}


def make_ctrl(spec, env):
    if spec == "jump_expert":
        from jump_expert import JumpExpert
        ex = JumpExpert(env)

        class C:
            def reset(self, env):
                ex.reset()

            def act(self, obs):
                return ex.act(obs)
        return C()
    return bench._make_ctrl(spec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctrl", required=True, help="模型 zip / lqr / lqr_real / jump_expert")
    ap.add_argument("--scene", choices=["terrain", "jump", "stairs", "dock"], default="terrain")
    ap.add_argument("--row", default="slope_up")
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--heights", type=float, nargs="+", default=[0.04, 0.08, 0.12])
    ap.add_argument("--vx", type=float, default=0.6, help="terrain / jump 的前進速度 (jump 設 0 = 原地跳)")
    ap.add_argument("--secs", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", required=True)
    ap.add_argument("--video", action="store_true")
    a = ap.parse_args()
    secs = a.secs or {"terrain": 9.0, "jump": 2.0 + 2.0 * len(a.heights), "stairs": 8.0, "dock": 10.0}[a.scene]

    env, opt = make_env(a)
    ctrl = make_ctrl(a.ctrl, env)
    obs, _ = env.reset(seed=a.seed, options=opt or None)
    ctrl.reset(env)
    if a.scene in ("terrain", "jump"):
        vx = a.vx
        env.fixed_cmd, env.cmd = (vx, 0.0), np.array([vx, 0.0])

    log = TrajLog(env.m, fps=50)
    frames, rend = [], None
    if a.video:
        import mujoco
        rend = mujoco.Renderer(env.m, 480, 720)
        cam = mujoco.MjvCamera()
        cam.distance, cam.elevation, cam.azimuth = 3.2, -15, 120
    events, jt_prev, cur, fell = [], -1, None, False
    for k in range(int(secs * 50)):
        obs, r, term, trunc, info = env.step(ctrl.act(obs))
        jt = getattr(env, "j_t", -1)
        if jt >= 0 and jt_prev < 0:
            cur = dict(kind="jump", t0=float(env.d.time), h_cmd=float(env.h_cmd), c_max=0.0, t_apex=None, t_land=None)
            events.append(cur)
        if cur is not None and jt >= 0:
            c = float(info.get("clear", 0.0))
            if info.get("air") and c > cur["c_max"]:
                cur["c_max"], cur["t_apex"] = c, float(env.d.time)
            if cur["t_apex"] is not None and not info.get("air") and cur["t_land"] is None:
                cur["t_land"] = float(env.d.time)
        jt_prev = jt
        log.maybe(env.d, "jump" if jt >= 0 else "run", vx=float(info["vx"]), clear=float(info.get("clear", 0.0)))
        if rend is not None and k % 2 == 0:
            cam.lookat[:] = env.d.qpos[:3]
            rend.update_scene(env.d, cam)
            frames.append(rend.render())
        if term:
            fell = True
            break

    P = np.array(log.pos)[:, 0, :2]                              # 機身 xy 軌跡
    meta = dict(scene="rl", rl_scene=a.scene, ctrl=a.ctrl, fell=fell, secs=float(env.d.time),
                events=[e for e in events if e["t_apex"] is not None] + [e for e in events if e["t_apex"] is None])
    lo, hi = P.min(0) - MARGIN, P.max(0) + MARGIN
    if hasattr(env, "T"):
        import terrain as tr
        T = env.T
        j0, j1 = [int(np.clip(v / tr.RES, 0, T.nx - 1)) for v in (lo[0], hi[0])]
        i0, i1 = [int(np.clip(v / tr.RES, 0, T.ny - 1)) for v in (lo[1], hi[1])]
        H = T.H[i0:i1 + 1, j0:j1 + 1].copy()
        rows = np.array([T.row_at(0.0, (i + 0.5) * tr.RES) or "" for i in range(i0, i1 + 1)])
        H[rows == "friction"] = 0.0                              # 摩擦列: 方塊頂 = 0 (方塊另外畫)
        tp = os.path.join(LOG, a.name + "_terrain.npz")
        np.savez_compressed(tp, H=H, x0=(j0 + 0.5) * tr.RES, y0=(i0 + 0.5) * tr.RES, res=tr.RES, rows=rows)
        boxes = [list(map(float, b)) for b in T.boxes
                 if lo[0] - b[2] < b[0] < hi[0] + b[2] and lo[1] - b[3] < b[1] < hi[1] + b[3]]
        docks = [list(map(float, d)) for d in T.docks if lo[0] < d[0] < hi[0] and lo[1] < d[1] < hi[1]]
        meta["terrain"] = dict(file=os.path.basename(tp), boxes=boxes, docks=docks, row=a.row, level=a.level)
    if getattr(env, "feat", None):
        meta["obstacles"] = [dict(kind=f["kind"], x=float(f["x"]), y=float(f["y"]), yaw=float(f["yaw"]),
                                  val=float(f["val"]), hx=be.PLAT_HX) for f in env.feat if "x" in f]
    os.makedirs(LOG, exist_ok=True)
    path = os.path.join(LOG, a.name + ".npz")
    log.save(path, meta=meta)
    print(f"→ {path}  ({len(log.t)} 幀, {env.d.time:.1f} s, {'跌倒' if fell else '完成'})")
    for e in meta["events"]:
        if e["t_apex"] is not None:
            print(f"   跳 @ {e['t0']:.2f} s 目標 {e['h_cmd'] * 100:.0f} cm → 頂點 {e['c_max'] * 100:.1f} cm @ {e['t_apex']:.2f} s")
    if frames:
        import imageio
        out = os.path.join(HERE, "runs", "record")
        os.makedirs(out, exist_ok=True)
        imageio.mimsave(os.path.join(out, a.name + ".mp4"), frames, fps=25)
        print("   預覽", os.path.join(out, a.name + ".mp4"))


if __name__ == "__main__":
    main()
