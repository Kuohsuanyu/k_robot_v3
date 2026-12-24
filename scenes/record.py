# 錄下一條路線的真實模擬動作給 Blender 算圖：python record.py <onnx> <路線> <輸出.npz> [k1_v7.xml] [種子]
import sys; sys.stdout.reconfigure(encoding="utf-8")
import walk as W
from mjsim import *
if __name__ == "__main__":
    ctl, nm, out = sys.argv[1:4]; rb = sys.argv[4] if len(sys.argv) > 4 else "k1_v7.xml"; k = int(sys.argv[5]) if len(sys.argv) > 5 else 0; W.REC = []; _, r = W.job((nm, k, ctl, rb, 0.)); m, _, _ = W.model(nm, rb, 0.); A = np.array(W.REC); n = m.nbody - 1
    np.savez_compressed(out, t=A[:, 0], p=A[:, 1:1 + 3 * n].reshape(-1, n, 3), q=A[:, 1 + 3 * n:].reshape(-1, n, 4), names=np.array([m.body(i + 1).name for i in range(n)]), rw=RW, robot=rb, scene=W.SC[nm][0], result=r["result"]); print(nm, r["result"], "%.1f 秒" % r["t"], A.shape, [m.body(i + 1).name for i in range(n)])
