# 遙控器位元組 → 解碼 → 仲裁 → 航向鎖定。模擬和實機共用；每 20 ms 呼叫一次 tick()
from arbiter import *
import crsf


class Pilot:
    def __init__(s, cfg=None): s.a = Arbiter(cfg); s.p = crsf.Parser(); s.rc = Rc(); s.auto = Auto(); s.head = None; s.mode = LOCK; s.x = None; s.tz = s.tp = 0.
    KP, KI, VH, ZH = .9, .5, .30, .60      # 停車定點：位置增益、積分增益、最大修正速度 m/s、超過這個距離就重新定點（被人推開時不硬拉回來）
    def park(s, t, o, v):
        """停下後記住位置，滑開就下反向小指令拉回。v＝輪子里程算出的前進速度 m/s；沒有里程就不修正"""
        dt = min(max(t - s.tp, 0.), .1); s.tp = t
        if v is None or not math.isfinite(v) or not o.torque or abs(o.vx) > 1e-6: s.x = None; s.tz = t; return 0.
        if s.x is None:      # 等它先停下來（最多等 0.8 秒）再定點
            if abs(v) > .10 and t - s.tz < .8: return 0.
            s.x = s.i = 0.
        s.x += v * dt
        if abs(s.x) > s.ZH: s.x = s.i = 0.
        s.i = min(max(s.i + s.KI * s.x * dt, -s.VH), s.VH); return min(max(-s.KP * s.x - s.i, -s.VH), s.VH)
    def nav(s, t, vx, wz, height=None): s.auto = Auto(t, vx, wz, height)
    def tick(s, t, rx=b"", yaw=0., estop=False, v=None, rc=None):
        """rx＝這段時間從接收機讀到的位元組；v＝輪子里程速度（有給才會停車定點）；rc＝已解好的遙控狀態（PS5 手把用，給了就不看 rx）。回傳 (Out, 要維持的航向)"""
        for ch in s.p.feed(rx): s.rc = crsf.to_rc(ch, t)
        if rc is not None: s.rc = rc
        o = s.a.step(t, s.rc, s.auto, estop)
        # 轉彎中或剛換手：航向目標跟著現在的方向走。否則放開搖桿後，策略會自己轉回換手前的航向
        if s.head is None or o.mode != s.mode or abs(o.wz) > 1e-6: s.head = yaw
        s.mode = o.mode; o.vx += s.park(t, o, v); return o, s.head


def frame(vx=0., wz=0., height=0., limit=1., arm=True, kill=False, mode=1, resume=False):
    """把搖桿狀態包成 CRSF 封包（測試與電腦端遙控用）。mode：−1 停住、0 手動、1 允許自動"""
    c = lambda x: round(crsf.MID + x * (crsf.HI - crsf.MID if x > 0 else crsf.MID - crsf.LO)); ch = [crsf.MID] * 16; m = crsf.MAP
    for k, x in dict(vx=vx, wz=-wz, height=height, limit=2 * limit - 1, arm=1 if arm else -1, mode=mode, kill=1 if kill else -1, resume=1 if resume else -1).items(): ch[m[k]] = c(x)
    return crsf.pack(ch)
