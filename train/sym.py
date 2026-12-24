# 左右鏡射（給 rsl_rl 內建 Symmetry 用）。方法：Mittal 等 arXiv 2403.04359；寫法參考 isaaclab_tasks 的 anymal mdp/symmetry.py
# 整個世界對鉛直面鏡射：向量 y 變號、軸向量（角速度）x,z 變號、左右腿互換。排列與 k1_env._frame / _get_observations 一致
import torch
LR6 = [3, 4, 5, 0, 1, 2]; LR4 = [2, 3, 0, 1]
def _build():
    I, S = [], []
    def add(idx, sg=None): b = len(I); I.extend(b + j for j in idx); S.extend(sg or [1.] * len(idx))
    def frame(): add([0, 1, 2], [-1., 1., -1.]); add([0, 1, 2], [1., -1., 1.]); add([0, 1, 2], [1., -1., 1.]); add(LR4); add(LR6); add(LR6)
    hts = [13 * (8 - r) + c for r in range(9) for c in range(13)]      # 高度掃描：x 內層 13、y 外層 9
    for _ in range(5): frame()
    n0 = len(I); add(hts); A = (list(I), list(S)); I.clear(); S.clear(); frame()
    add([0, 1, 2], [1., -1., 1.]); add([3, 4, 5, 0, 1, 2], [1., -1., 1.] * 2); add([1, 0]); add([0]); add([0]); add(LR6); add(hts); add([1, 0]); add([0]); return n0, A, (list(I), list(S))
N0, ACT, CRI = _build()
def _side(T, n): return (list(T[0][:n]) + [n], list(T[1][:n]) + [-1.])      # 最後一欄是慣用腳：位置不變、變號
def _m(x, T): n = x.shape[-1]; T = _side(T, n - 1) if n in (N0 + 1, N0 + 118, len(CRI[0]) + 1) else T; i, s = T; return x[..., torch.tensor(i[:n], device=x.device)] * torch.tensor(s[:n], device=x.device, dtype=x.dtype)
def mirror_action(a): return a[..., LR6]
def augment(env=None, obs=None, actions=None):
    if obs is not None:
        assert obs["policy"].shape[-1] in (N0, N0 + 1, N0 + 117, N0 + 118) and obs["critic"].shape[-1] in (len(CRI[0]), len(CRI[0]) + 1), (obs["policy"].shape, obs["critic"].shape, len(CRI[0])); m = obs.clone(); m["policy"] = _m(obs["policy"], ACT); m["critic"] = _m(obs["critic"], CRI); obs = torch.cat([obs, m], 0)
    if actions is not None: actions = torch.cat([actions, mirror_action(actions)], 0)
    return obs, actions
