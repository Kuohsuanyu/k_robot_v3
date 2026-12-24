# K1 指令仲裁：遙控器永遠優先於自動導航。只用標準函式庫，模擬和實機共用同一份。
#
# 優先順序（高 → 低）
#   1. 斷電 KILL   ：遙控器的斷電開關或機身急停。扭力歸零，機器人會倒下。鎖住，要人工重新解鎖。
#   2. 停住 HOLD   ：遙控器停止鍵、遙控斷線、自動導航斷線。速度歸零，但仍保持平衡。
#   3. 遙控 MANUAL ：搖桿一動，同一個控制週期（20 ms）就接管；放開搖桿是原地平衡，不會自己跳回自動。
#   4. 自動 AUTO   ：要遙控器按「繼續」才會進入；遙控器必須保持連線。
#
# 輪足機器人斷電就會倒，所以「停住」和「斷電」一定要分成兩個開關。
# 參考：PX4 動搖桿就接管與遙控斷線保護；ROS twist_mux 的優先權、逾時與鎖定。
import math
from dataclasses import dataclass, field

LOCK, KILL, HOLD, MANUAL, AUTO = "LOCK", "KILL", "HOLD", "MANUAL", "AUTO"


@dataclass
class Rc:
    """遙控器一次的狀態。搖桿 −1～1；t 是收到的時間（秒，單調時鐘）"""
    t: float = -1e9
    vx: float = 0.; wz: float = 0.          # 前後、轉向（正＝左轉）
    height: float = 0.                      # 機身高度旋鈕 −1～1
    limit: float = 1.                       # 速度上限旋鈕 0～1，對遙控和自動都有效
    arm: bool = False                       # 解鎖開關
    kill: bool = False                      # 斷電開關
    stop: bool = False                      # 停住鍵
    resume: bool = False                    # 「繼續自動」鍵（按下的瞬間有效）


@dataclass
class Auto:
    t: float = -1e9; vx: float = 0.; wz: float = 0.; height: float = None


@dataclass
class Cfg:
    v_max: float = 1.0; w_max: float = 1.0                      # 訓練範圍 ±1 m/s、±1 rad/s
    h_mid: float = .45; h_min: float = .42; h_max: float = .54  # 站立高度（訓練範圍）
    dead: float = .06; take: float = .12                        # 死區；超過 take 才算接管（避免雜訊誤觸）
    rc_lost: float = .25; auto_lost: float = .30                # 逾時（秒）
    a_rc: float = 2.0; a_auto: float = 1.0; a_stop: float = 2.0 # 加速度上限 m/s²
    aw: float = 6.0; ah: float = .15                            # 角加速度 rad/s²、高度變化 m/s
    center: float = .3                                          # 重新連線或解鎖後，搖桿要先回中這麼久


@dataclass
class Out:
    mode: str; vx: float; wz: float; h: float; torque: bool; why: str


def _ok(*x): return all(isinstance(v, (int, float)) and math.isfinite(v) for v in x)
def _c(x, a, b): return min(max(x, a), b)
def _step(a, b, d): return a + _c(b - a, -d, d)


class Arbiter:
    def __init__(s, cfg=None): s.c = cfg or Cfg(); s.reset()
    def reset(s):
        s.mode, s.why = LOCK, "開機，等待解鎖"; s.v = s.w = 0.; s.h = s.c.h_mid; s.t = None; s.tc = 0.; s.pres = s.parm = True; s.pkill = False; s.lost = True; s.events = []; s.hold_h = s.c.h_mid
    def _go(s, t, m, why):
        if m != s.mode: s.events.append((round(t, 3), s.mode, m, why))
        s.mode, s.why = m, why
    def shape(s, x): d = s.c.dead; return 0. if abs(x) < d else math.copysign((abs(x) - d) / (1 - d), x)
    def step(s, t, rc, auto=None, estop=False):
        """每個控制週期呼叫一次。rc、auto 是最近收到的一筆；estop＝機身急停接點"""
        c = s.c; dt = 0. if s.t is None else _c(t - s.t, 0., .1); s.t = t
        good = _ok(rc.vx, rc.wz, rc.height, rc.limit, rc.t); link = good and -.05 <= t - rc.t <= c.rc_lost; x, y = (_c(rc.vx, -1, 1), _c(rc.wz, -1, 1)) if good else (0., 0.); mid = max(abs(x), abs(y)) < c.dead
        s.tc = s.tc + dt if link and mid else 0.; armed = s.tc >= c.center - 1e-9; push = link and max(abs(x), abs(y)) > c.take
        res = link and rc.resume and not s.pres; ed = link and rc.arm and not s.parm
        if link: s.pres, s.parm = rc.resume, rc.arm
        fresh = auto is not None and _ok(auto.vx, auto.wz, auto.t) and -.05 <= t - auto.t <= c.auto_lost
        # ---- 由高到低判斷
        if estop or (link and rc.kill): s._go(t, KILL, "機身急停" if estop else "遙控器斷電")
        elif s.mode in (KILL, LOCK):      # 要「解鎖開關由關到開、搖桿回中」才恢復
            if ed and armed: s._go(t, HOLD, "已解鎖")
        elif link and not rc.arm: s._go(t, LOCK, "遙控器上鎖")
        elif not link: s.lost = True; s._go(t, HOLD, "遙控斷線")
        elif rc.stop: s._go(t, HOLD, "遙控器停止鍵")
        else:
            if s.lost and armed: s.lost = False                  # 斷線恢復後，搖桿先回中才能再接手
            if push and not s.lost: s._go(t, MANUAL, "搖桿接管")
            elif res and fresh and mid and not s.lost: s._go(t, AUTO, "遙控器允許自動")
            elif s.mode == AUTO and not fresh: s._go(t, HOLD, "自動導航斷線")
        # ---- 輸出
        lim = _c(rc.limit, 0., 1.) if link else 1.; V, W = c.v_max * lim, c.w_max * lim
        if s.mode in (KILL, LOCK): s.v = s.w = 0.; return Out(s.mode, 0., 0., s.h, False, s.why)
        if s.mode == MANUAL: v, w, a = s.shape(x) * V, s.shape(y) * W, c.a_rc
        elif s.mode == AUTO: v, w, a = _c(auto.vx, -V, V), _c(auto.wz, -W, W), c.a_auto
        else: v, w, a = 0., 0., c.a_stop
        if link: k = _c(rc.height, -1, 1); s.hold_h = c.h_mid + k * ((c.h_max - c.h_mid) if k > 0 else (c.h_mid - c.h_min))
        h = _c(auto.height, c.h_min, c.h_max) if s.mode == AUTO and auto.height is not None and _ok(auto.height) else s.hold_h
        if v * s.v < 0 or abs(v) < abs(s.v): a = max(a, c.a_stop)      # 減速一律用較快的上限
        s.v, s.w, s.h = _step(s.v, v, a * dt), _step(s.w, w, c.aw * dt), _step(s.h, h, c.ah * dt)
        return Out(s.mode, s.v, s.w, s.h, True, s.why)
