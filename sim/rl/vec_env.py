"""每個子行程跑多個環境的 VecEnv (Windows 行程間通訊延遲大, 一次傳一批比較划算)。"""
import multiprocessing as mp

import cloudpickle
import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv


def _worker(remote, blob):
    envs = [f() for f in cloudpickle.loads(blob)]
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            out = []
            for e, a in zip(envs, data):
                o, r, te, tr, info = e.step(a)
                done = te or tr
                if done:
                    info["terminal_observation"] = o
                    info["TimeLimit.truncated"] = tr and not te
                    o, _ = e.reset()
                out.append((o, r, done, info))
            remote.send(out)
        elif cmd == "reset":
            remote.send([e.reset()[0] for e in envs])
        elif cmd == "close":
            remote.close()
            break
        elif cmd == "spaces":
            remote.send((envs[0].observation_space, envs[0].action_space))
        elif cmd == "call":              # env_method: 呼叫每個環境 (最內層) 的方法, 例如 set_lagrange
            name, args, kw = data
            remote.send([getattr(e.unwrapped, name)(*args, **kw) for e in envs])
        elif cmd == "getattr":
            remote.send([getattr(e.unwrapped, data, None) for e in envs])


class BatchedSubprocVecEnv(VecEnv):
    def __init__(self, env_fns, n_workers):
        self.n = len(env_fns)
        chunks = np.array_split(np.arange(self.n), n_workers)
        ctx = mp.get_context("spawn")
        self.remotes, self.procs, self.chunks = [], [], [c for c in chunks if len(c)]
        for c in self.chunks:
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, cloudpickle.dumps([env_fns[i] for i in c])), daemon=True)
            p.start()
            b.close()
            self.remotes.append(a)
            self.procs.append(p)
        self.remotes[0].send(("spaces", None))
        obs_space, act_space = self.remotes[0].recv()
        super().__init__(self.n, obs_space, act_space)

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        return np.concatenate([np.stack(r.recv()) for r in self.remotes])

    def step_async(self, actions):
        for r, c in zip(self.remotes, self.chunks):
            r.send(("step", actions[c]))

    def step_wait(self):
        res = [x for r in self.remotes for x in r.recv()]
        o, rew, done, infos = zip(*res)
        return np.stack(o), np.array(rew, np.float32), np.array(done), list(infos)

    def close(self):
        for r in self.remotes:
            r.send(("close", None))
        for p in self.procs:
            p.join()

    def get_attr(self, name, indices=None):
        for r in self.remotes:
            r.send(("getattr", name))
        return [x for r in self.remotes for x in r.recv()]

    def set_attr(self, name, value, indices=None):
        pass

    def env_method(self, name, *args, indices=None, **kw):
        """對所有環境呼叫方法 (indices 不支援, 一律全部)"""
        for r in self.remotes:
            r.send(("call", (name, args, kw)))
        return [x for r in self.remotes for x in r.recv()]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.n
