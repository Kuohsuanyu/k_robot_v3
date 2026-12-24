# LQR 基準控制檢查：站立、速度、轉向、高度、抗推、含手臂
from mjsim import *
sys.stdout.reconfigure(encoding="utf-8")
for rb in sys.argv[1:]:
    m = build(terrain("flat"), rb); c = LQR(); print("==", rb)
    def st(n, r, k=None): L = r["log"]; q = L[len(L) // 2:]; print("%-16s %s t=%.1f 末 x %.2f z %.3f｜後半 vx %.3f±%.3f wz %.3f 俯仰 %.1f°｜扭力 RMS %s 峰值 %s" % (n, r["result"], r["t"], r["x"], r["z"], q[:, 6].mean(), q[:, 6].std(), q[:, 11].mean(), np.degrees(q[:, 4]).mean(), r["rms"][:3], r["peak"][:3]), flush=True)
    st("站立 8 s", run(m, c, (0, 0), 8, log=True))
    for v in (.5, 1., 2., -1.): st("前進 %.1f" % v, run(m, c, (v, 0), 7, log=True))
    st("轉向 1.0", run(m, c, (0, 1.), 6, log=True)); st("邊走邊轉", run(m, c, (1., .8), 6, log=True))
    for h in (.32, .56): st("髖高 %.2f" % h, run(m, c, (.5, 0, h), 6, log=True))
    for F in (100, 200, 300): st("前推 %d N 0.2 s" % F, run(m, c, (0, 0), 6, push=(2., np.array([F, 0, 0]), .2), log=True))
    st("側推 150 N 0.2 s", run(m, c, (0, 0), 6, push=(2., np.array([0, 150, 0]), .2), log=True))
