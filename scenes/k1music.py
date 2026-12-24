# 自己合成的配樂（沒有用任何外部音樂，沒有版權問題）：python k1music.py <秒數> <輸出.wav> [切點秒數,…]
import sys, numpy as np, wave
from scipy.signal import butter, lfilter
SR = 44100; BPM = 100; B = 60 / BPM      # 一拍 0.6 秒，分鏡長度都是 0.6 的倍數
hz = lambda n: 440 * 2 ** ((n - 69) / 12)
def lp(x, f, o=2): b, a = butter(o, f / (SR / 2)); return lfilter(b, a, x)
def hp(x, f, o=2): b, a = butter(o, f / (SR / 2), "high"); return lfilter(b, a, x)
def make(T, cuts=(), seed=1):
    n = int(T * SR); t = np.arange(n) / SR; L, R = np.zeros(n), np.zeros(n); rng = np.random.default_rng(seed); add = lambda x, at, g=1., pan=0.: (lambda i, m: (L.__setitem__(slice(i, i + m), L[i:i + m] + x[:m] * g * (1 - max(0, pan))), R.__setitem__(slice(i, i + m), R[i:i + m] + x[:m] * g * (1 + min(0, pan)))))(int(at * SR), max(0, min(len(x), n - int(at * SR))))
    CH = [(45, 57, 60, 64), (41, 57, 60, 65), (48, 55, 60, 64), (43, 55, 59, 62)]; bar = 4 * B; nb = int(np.ceil(T / bar))
    for b in range(nb):      # 鋪底和弦
        m = int(min(bar * 1.15, T - b * bar) * SR)
        if m < 200: continue
        u = np.arange(m) / SR; env = np.minimum(1, u / .5) * np.minimum(1, (m / SR - u) / .5).clip(0)
        for j, k in enumerate(CH[b % 4][1:]):
            for d, p in ((-.07, -.6), (.07, .6)): f = hz(k + d); x = sum(np.sin(2 * np.pi * f * h * u + h) / h for h in range(1, 7)); add(lp(x, 500 + 900 * min(1, b / 6)) * env, b * bar, .030, p)
        f = hz(CH[b % 4][0] - 12)
        for s in range(8):      # 低音八分音符
            v = np.arange(int(.28 * SR)) / SR; x = np.tanh(2 * np.sin(2 * np.pi * f * v)) * np.exp(-v * 7) * np.minimum(1, v / .004)
            if b >= 1: add(x, b * bar + s * B / 2, .15 if s % 2 else .20)
        for s in range(16):      # 琶音
            if b >= 1: k = CH[b % 4][1 + (s * 3) % 3 if s % 4 else 1] + 12 * (1 + (s % 8 == 5)); v = np.arange(int(.22 * SR)) / SR; add(np.sin(2 * np.pi * hz(k) * v + 1.5 * np.sin(4 * np.pi * hz(k) * v) * np.exp(-v * 18)) * np.exp(-v * 14), b * bar + s * B / 4, .045, .5 * np.sin(s * 1.7))
    duck = np.ones(n)
    for i in range(int(T / B) + 1):      # 大鼓、拍手、鈸
        at = i * B
        if at >= T - .7: break
        if i >= 4: v = np.arange(int(.3 * SR)) / SR; add(np.sin(2 * np.pi * (46 * v + 9 * (1 - np.exp(-v * 28)) * .9)) * np.exp(-v * 11), at, .52); j = int(at * SR); q = min(n - j, int(.32 * SR)); duck[j:j + q] = np.minimum(duck[j:j + q], .45 + .55 * np.arange(q) / (.32 * SR))
        if i >= 8 and i % 2: v = np.arange(int(.16 * SR)) / SR; add(hp(rng.standard_normal(len(v)), 1400) * np.exp(-v * 28), at, .085)
        for z in (.5,) if i < 12 else (.25, .5, .75):
            if i >= 4: v = np.arange(int(.05 * SR)) / SR; add(hp(rng.standard_normal(len(v)), 7000) * np.exp(-v * 90), at + z * B, .05, .3)
    L2, R2 = L * (.35 + .65 * duck), R * (.35 + .65 * duck)
    L[:], R[:] = 0, 0
    for c in cuts:      # 換鏡頭：低頻衝擊＋前面一小段掃頻
        v = np.arange(int(.9 * SR)) / SR; add(np.sin(2 * np.pi * (34 * v + 6 * (1 - np.exp(-v * 12)))) * np.exp(-v * 4.5), c, .30); m = int(.35 * SR); w = hp(rng.standard_normal(m), 2500) * (np.arange(m) / m) ** 3
        if c > .4: add(w, c - .35, .05)
    x = np.stack([L2 + L, R2 + R], 1); e = np.minimum(1, t / .3) * np.clip((T - t) / 1.6, 0, 1); x *= e[:, None]; return np.tanh(x * 1.25) * .8 / max(1e-6, np.abs(np.tanh(x * 1.25)).max())
def save(f, x):
    w = wave.open(f, "wb"); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()); w.close()
if __name__ == "__main__": save(sys.argv[2], make(float(sys.argv[1]), [float(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else ()))
