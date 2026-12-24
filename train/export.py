# 檢查點 → ONNX（不必啟動模擬）：python export.py runs\s1\model_100.pt [輸出.onnx]
import sys, torch, torch.nn as nn
p = sys.argv[1]; S = torch.load(p, map_location="cpu", weights_only=False)["actor_state_dict"]; o = sys.argv[2] if len(sys.argv) > 2 else p.replace(".pt", ".onnx"); L = sorted({int(k.split(".")[1]) for k in S if k.startswith("mlp.")}); M = []
for i, k in enumerate(L): w = S["mlp.%d.weight" % k]; l = nn.Linear(w.shape[1], w.shape[0]); l.weight.data, l.bias.data = w, S["mlp.%d.bias" % k]; M += [l] + ([nn.ELU()] if i < len(L) - 1 else [])
class A(nn.Module):
    def __init__(s): super().__init__(); s.m = nn.Sequential(*M); s.register_buffer("u", S["obs_normalizer._mean"]); s.register_buffer("d", S["obs_normalizer._std"])
    def forward(s, obs): return s.m((obs - s.u) / (s.d + 1e-2))
torch.onnx.export(A().eval(), torch.zeros(1, S["mlp.0.weight"].shape[1]), o, input_names=["obs"], output_names=["actions"], opset_version=18, dynamo=False); print(o)
