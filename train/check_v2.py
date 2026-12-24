# 比對：第二代起點輸出＝舊策略；ONNX＝torch。先跑 train2.py --check
import numpy as np, onnxruntime as ort, os
H = os.path.dirname(os.path.abspath(__file__)); q = np.load(os.path.join(H, "runs", "_chk_v2", "check.npz")); x, y = q["x"], q["y"]; S = lambda f: ort.InferenceSession(f, providers=["CPUExecutionProvider"]); R = lambda s, v: np.concatenate([s.run(None, {s.get_inputs()[0].name: v[i:i + 1].astype(np.float32)})[0] for i in range(len(v))])
print("舊策略與第二代起點 最大差 %.2e" % abs(R(S(os.path.join(H, "runs", "s4d", "model_799.onnx")), x[:, :125]) - y).max()); print("ONNX 與 torch 最大差 %.2e" % abs(R(S(os.path.join(H, "runs", "_chk_v2", "check.onnx")), x) - y).max(), "動作範圍", y.min().round(2), y.max().round(2))
