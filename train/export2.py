# 第二代檢查點 → ONNX（CPU，不開模擬器）：python export2.py runs\v2a\model_100.pt
import sys, os, types, torch
from tensordict import TensorDict
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.stdout.reconfigure(encoding="utf-8")
# k1_v2 會載入 isaaclab；這裡只要網路部分，所以抽出類別原始碼執行
src = open(os.path.join(H, "k1_v2.py"), encoding="utf-8").read(); i, j = src.index("class EstActor"), src.index("class EstPPO"); from rsl_rl.models import MLPModel; from rsl_rl.modules import MLP; import torch.nn as nn
G = dict(MLPModel=MLPModel, MLP=MLP, nn=nn, torch=torch, F0=25, HE=10, HP=5, NH=117, NE=12, NZ=32, __name__="k1_v2_net"); exec(src[i:j], G)
for p in sys.argv[1:]:
    A = torch.load(p, weights_only=False, map_location="cpu")["actor_state_dict"]; o = TensorDict(dict(policy=torch.zeros(1, 250), height=torch.zeros(1, 118)), batch_size=[1]); m = G["EstActor"](o, {"actor": ["policy", "height"]}, "actor", 6, hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True, distribution_cfg=dict(class_name="GaussianDistribution", init_std=.8)); m.load_state_dict(A); m.eval()
    e = m.as_onnx().eval(); f = p[:-3] + ".onnx"; torch.onnx.export(e, e.get_dummy_inputs(), f, input_names=["obs"], output_names=["actions", "est"], opset_version=18, dynamo=False); print("匯出", f)
