# 出外觀圖：無手臂／有手臂 × 兩個視角
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim2sim"))
from mjsim import *
import imageio.v3 as iio
O = []
for rb in ("k1_v7.xml", "k1_v7_arm.xml"):
    m = build(terrain("flat"), rb, visual=True); r = Robot(m); R = mujoco.Renderer(m, 720, 640); o = mujoco.MjvOption(); o.geomgroup[:] = [1, 1, 1, 0, 0, 0]; c = mujoco.MjvCamera(); c.lookat[:] = [0, 0, .62]; c.distance = 2.5; c.elevation = -12
    for az in (140, 230): c.azimuth = az; R.update_scene(r.d, c, o); O.append(R.render().copy())
iio.imwrite(os.path.join(MOD, "img", "model2.png"), np.hstack(O)[:, :, :3])
