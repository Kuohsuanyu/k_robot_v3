# 出影片：python video.py <lqr|策略.onnx> <輸出資料夾> [情境關鍵字,...]。每個情境一段 mp4（含中文字幕）
import suite; from suite import *
import imageio.v2 as iio
from PIL import Image, ImageDraw, ImageFont
FT = ImageFont.truetype(r"C:\Windows\Fonts\msjh.ttc", 26)
def cap(im, s): I = Image.fromarray(im); d = ImageDraw.Draw(I, "RGBA"); d.rectangle([0, 0, I.width, 44], fill=(0, 0, 0, 130)); d.text((14, 6), s, font=FT, fill="white"); return np.asarray(I)
def shot(m, r, R, o, c): c.lookat[:] = [r.d.qpos[0], r.d.qpos[1], r.d.qpos[2] - .15]; R.update_scene(r.d, c, o); return R.render().copy()
def one(a):
    key, ctrl, out, rb = a; o = mujoco.MjvOption(); o.geomgroup[:] = [1, 1, 1, 0, 0, 0]; c = mujoco.MjvCamera(); c.distance, c.elevation, c.azimuth = 3.3, -16, 75; F = []; tag = "LQR" if ctrl == "lqr" else "RL"
    i = [j for j, q in enumerate(CASES) if key in q[0]][0]; nm, t, mu, kw, v = CASES[i]; T = terrain(t, mu, seed=1, **kw); m = build(T, rb, visual=True); R = mujoco.Renderer(m, 720, 1280); g = T["goal"]; k = make(ctrl)
    r = run(m, k, (v, 0), T=min(14, 4 + 2 * g / v), goal=(g, T["h"]), z0=T.get("z0", 0), seed=1, frames=(lambda r: F.append(cap(shot(m, r, R, o, c), "%s｜%s｜%.1f s" % (nm, tag, r.d.time))), 16)); F += [cap(F[-1][:, :, :3], "%s｜%s｜結果：%s" % (nm, tag, r["result"]))] * 25
    f = os.path.join(out, "%s_%s.mp4" % (tag, "".join(q if q.isalnum() else "_" for q in key))); iio.mimwrite(f, F, fps=25, quality=7, macro_block_size=16); return f, len(F)
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); ctrl, out, keys = sys.argv[1], sys.argv[2], sys.argv[3].split(","); rb = sys.argv[4] if len(sys.argv) > 4 else "k1_v7.xml"; os.makedirs(out, exist_ok=True)
    with ProcessPoolExecutor(3) as ex: [print(x, flush=True) for x in ex.map(one, [(k, ctrl, out, rb) for k in keys])]
