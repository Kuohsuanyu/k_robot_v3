# 模型檢查：關節方向、限位、外觀、靜態扭力。（MuJoCo 環境）
import os, sys, json, math; os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mujoco, imageio.v3 as iio
sys.stdout.reconfigure(encoding="utf-8")
def scene(f, extra=""):
    x = open(f, encoding="utf-8").read()
    return x.replace("<asset>", '<visual><global offwidth="1600" offheight="900"/><headlight ambient=".45 .45 .45" diffuse=".5 .5 .5"/></visual>\n<asset><texture name="g" type="2d" builtin="checker" rgb1=".8 .82 .85" rgb2=".7 .72 .75" width="300" height="300"/><material name="g" texture="g" texrepeat="1 1" texuniform="true"/><texture type="skybox" builtin="gradient" rgb1=".9 .93 .97" rgb2=".6 .7 .8" width="64" height="64"/>', 1).replace("<worldbody>", '<worldbody><light pos="1 -2 4" dir="-.2 .4 -1" diffuse=".5 .5 .5"/><geom name="floor" type="plane" size="30 30 .1" material="g" contype="2" conaffinity="1" friction="0.9 0.01 0.001" condim="4"/>' + extra, 1)
if __name__ == "__main__":
    os.makedirs("img", exist_ok=True); ims = []
    for f in ("k1_v7.xml", "k1_v7_arm.xml"):
        m = mujoco.MjModel.from_xml_string(scene(f), {("meshes/" + n): open("meshes/" + n, "rb").read() for n in os.listdir("meshes")}); d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
        c = d.subtree_com[1]; w = d.xpos[mujoco.mj_name2id(m, 1, "wheel_L")]; print(f, "總質量 %.2f，重心 x %.4f z %.3f，輪軸 x %.4f z %.3f，輪底 %.4f" % (m.body_subtreemass[1], c[0], c[2], w[0], w[2], w[2] - .254), "接觸", [(m.geom(q.geom1).name, m.geom(q.geom2).name) for q in d.contact[: d.ncon]])
        r = mujoco.Renderer(m, 640, 560); cam = mujoco.MjvCamera(); cam.lookat[:] = (0, 0, .55); cam.distance = 2.1; row = []
        for az, el in ((150, -12), (90, -5), (180, -5)): cam.azimuth, cam.elevation = az, el; r.update_scene(d, cam); row.append(r.render().copy())
        ims.append(np.hstack(row)); r.close()
        if f == "k1_v7.xml":
            # 關節方向：+髖 → 膝往後（−x）；+輪 → 往前滾
            q = d.qpos.copy(); d.qpos[7] += .2; mujoco.mj_kinematics(m, d); print("髖 +0.2 rad → 膝 x 變化 %.3f（應為負）" % (d.xpos[mujoco.mj_name2id(m, 1, "shank_L")][0] + .320 * math.sin(q[7]))); d.qpos[:] = q
            tot = .5 * m.body_subtreemass[1] * 9.81 - 9.81 * m.body_mass[mujoco.mj_name2id(m, 1, "wheel_L")]
            for D in (.30, .36, .40, .44, .48, .52, .56): h = math.acos(D / .64); print("  髖到輪 %.2f m：髖 %.0f° 膝 %.0f° 靜態膝扭力 ≈ %.1f N·m（額定 40）" % (D, math.degrees(h), -2 * math.degrees(h), tot * .32 * math.sin(h)))
            # 自碰撞掃描（完整活動範圍）
            m2 = m; bad = set(); m2.geom_conaffinity[:] = np.where(m2.geom_contype > 0, 3, 0); m2.geom_conaffinity[0] = 0; m2.geom_contype[0] = 0
            for h in np.radians(np.linspace(5, 100, 20)):
                for k in np.radians(np.linspace(-140, -38, 20)):
                    d.qpos[:] = q; d.qpos[7] = d.qpos[10] = h; d.qpos[8] = d.qpos[11] = k; d.qpos[2] = 5; mujoco.mj_kinematics(m2, d); mujoco.mj_collision(m2, d)
                    for c_ in d.contact[: d.ncon]:
                        n = tuple(sorted((m.geom(c_.geom1).name, m.geom(c_.geom2).name)))
                        if c_.dist < -.002 and not (n[0].startswith("col_hip") and n[1].startswith("col_km")): bad.add((n, int(np.degrees(h)), int(np.degrees(k))))
            p = {}; [p.setdefault(a, []).append((h, k)) for a, h, k in bad]; print("活動範圍內碰撞幾何重疊：", {k: (len(v), v[:3]) for k, v in p.items()} or "無")
    iio.imwrite("img/model.png", np.vstack(ims))
