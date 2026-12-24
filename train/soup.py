# 檢查點權重平均（model soup）：python soup.py 輸出.pt a.pt b.pt …（可寫 a.pt@權重）；要是同一條訓練線接續出來的才有意義
import sys, torch
o, L = sys.argv[1], [x.rsplit("@", 1) if "@" in x else (x, 1.) for x in sys.argv[2:]]; W = [float(w) for _, w in L]; D = [torch.load(f, map_location="cpu", weights_only=False) for f, _ in L]; k = "actor_state_dict"
assert all(d[k].keys() == D[0][k].keys() for d in D); D[0][k] = {n: (sum(w * d[k][n] for w, d in zip(W, D)) / sum(W)) if v.is_floating_point() else v for n, v in D[0][k].items()}; D[0].pop("optimizer_state_dict", None); torch.save(D[0], o); print(o)
