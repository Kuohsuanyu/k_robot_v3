# 仲裁與解碼的單元測試：python test_arbiter.py
import math, random, sys
from arbiter import *
import crsf
DT = .02
class Sim:
    """假的遙控器與導航：預設每 20 ms 各送一筆"""
    def __init__(s): s.a = Arbiter(); s.t = 0.; s.rc = dict(arm=False); s.link = s.nav = True; s.au = dict(vx=.8, wz=0.); s.es = False; s.lr = Rc(); s.la = Auto()
    def run(s, sec, **k):
        s.rc.update(k); L = []
        for _ in range(max(1, round(sec / DT))):
            s.t += DT
            if s.link: s.lr = Rc(t=s.t, **s.rc)
            if s.nav: s.la = Auto(t=s.t, **s.au)
            L.append(s.a.step(s.t, s.lr, s.la, s.es))
        return L
    def ready(s): s.run(.5); s.run(.1, arm=True); assert s.a.mode == HOLD; return s
    def auto(s): s.ready(); s.run(.02, resume=True); s.run(2., resume=False); assert s.a.mode == AUTO and abs(s.a.v - .8) < 1e-6; return s
T = []
def test(f): T.append(f); return f

@test
def 開機一定上鎖():
    s = Sim(); o = s.run(1.); assert all(not x.torque and x.mode == LOCK for x in o)
    s = Sim(); o = s.run(1., arm=True); assert o[-1].mode == LOCK, "開機時解鎖開關已經是開，不可自動解鎖"
@test
def 搖桿沒回中不能解鎖(): s = Sim(); s.run(.5, vx=.8); assert s.run(.2, arm=True)[-1].mode == LOCK
@test
def 沒有遙控器允許就不會自動(): s = Sim().ready(); o = s.run(3.); assert all(x.mode == HOLD and x.vx == 0 for x in o)
@test
def 搖桿一個週期內接管():
    s = Sim().auto(); o = s.run(.02, vx=-1.)[0]; assert o.mode == MANUAL and o.vx < .8, o
    v = [x.vx for x in s.run(1.5)]; assert abs(v[-1] + 1) < 1e-6 and max(abs(b - a) for a, b in zip(v, v[1:])) <= 2 * DT + 1e-9
@test
def 放開搖桿不會自己跳回自動(): s = Sim().auto(); s.run(.5, vx=.5); o = s.run(5., vx=0.); assert o[-1].mode == MANUAL and o[-1].vx == 0
@test
def 按繼續才回自動(): s = Sim().auto(); s.run(.5, vx=.5); s.run(1., vx=0.); s.run(.02, resume=True); assert s.run(1., resume=False)[-1].mode == AUTO
@test
def 按住繼續鍵時搖桿仍然優先(): s = Sim().auto(); o = s.run(1., resume=True, vx=.6); assert all(x.mode == MANUAL for x in o)
@test
def 搖桿雜訊不會誤接管():
    s = Sim().auto(); random.seed(1)
    for _ in range(500): assert s.run(.02, vx=random.uniform(-.1, .1), wz=random.uniform(-.1, .1))[0].mode == AUTO
@test
def 遙控斷線要停住且不能續走():
    s = Sim().auto(); s.link = False; o = s.run(2.); i = next(i for i, x in enumerate(o) if x.mode == HOLD); assert i * DT <= .28 and o[-1].vx == 0 and o[-1].torque, i
    s.link = True; o = s.run(3.); assert all(x.mode == HOLD and x.vx == 0 for x in o), "恢復連線不可自己走"
@test
def 斷線恢復時搖桿推著不會暴衝():
    s = Sim().ready(); s.run(1., vx=1.); s.link = False; s.run(1.); s.link = True; o = s.run(1.); assert all(x.vx == 0 for x in o); s.run(.4, vx=0.); assert s.run(.5, vx=.5)[-1].mode == MANUAL
@test
def 導航斷線要停住(): s = Sim().auto(); s.nav = False; o = s.run(1.5); assert o[-1].mode == HOLD and o[-1].vx == 0 and o[-1].torque
@test
def 導航亂送數值要擋下():
    s = Sim().auto(); s.au = dict(vx=float("nan"), wz=0.); o = s.run(1.); assert o[-1].mode == HOLD and all(math.isfinite(x.vx) for x in o)
    s = Sim().auto(); s.au = dict(vx=50., wz=-99.); o = s.run(3.); assert max(abs(x.vx) for x in o) <= 1. and max(abs(x.wz) for x in o) <= 1.
@test
def 停止鍵優先於搖桿(): s = Sim().ready(); s.run(1., vx=1.); o = s.run(1., stop=True); assert o[0].mode == HOLD and o[-1].vx == 0 and o[-1].torque
@test
def 斷電最優先且會鎖住():
    for how in ("rc", "es"):
        s = Sim().auto(); o = s.run(.02, kill=True)[0] if how == "rc" else (setattr(s, "es", True), s.run(.02)[0])[1]; assert o.mode == KILL and not o.torque
        s.es = False; o = s.run(2., kill=False, vx=0.); assert all(not x.torque for x in o), "放開斷電不可自己恢復"
        s.run(.1, arm=False); assert s.run(.1, arm=True)[-1].mode == HOLD
@test
def 遙控斷線時機身急停仍有效(): s = Sim().auto(); s.link = False; s.run(1.); s.es = True; assert s.run(.02)[0].mode == KILL
@test
def 速度上限旋鈕對自動也有效(): s = Sim().auto(); assert abs(s.run(2., limit=.3)[-1].vx - .3) < 1e-6
@test
def 高度在訓練範圍內():
    s = Sim().ready(); assert abs(s.run(2., height=1.)[-1].h - .54) < 1e-6 and abs(s.run(2., height=-1.)[-1].h - .42) < 1e-6
@test
def 亂數長跑不會違反規則():
    rnd = random.Random(7); s = Sim(); pv = 0.
    for _ in range(60000):
        if rnd.random() < .05: s.rc.update({rnd.choice(["vx", "wz", "height"]): rnd.choice([0., 0., rnd.uniform(-1, 1)])})
        if rnd.random() < .02: k = rnd.choice(["arm", "stop", "resume", "kill"]); s.rc[k] = rnd.random() < (.8 if k == "arm" else .3)
        if rnd.random() < .01: s.link = rnd.random() < .8
        if rnd.random() < .01: s.nav = rnd.random() < .8
        if rnd.random() < .003: s.es = rnd.random() < .3
        o = s.run(.02)[0]; big = max(abs(s.rc.get("vx", 0)), abs(s.rc.get("wz", 0))) > .12
        assert not (o.mode == AUTO and s.link and big), "搖桿在動卻還在自動"; assert not ((s.es or (s.link and s.rc.get("kill"))) and o.torque)
        assert abs(o.vx) <= 1 and abs(o.wz) <= 1 and .42 - 1e-9 <= o.h <= .54 + 1e-9; assert not o.torque or abs(o.vx - pv) <= 2 * DT + 1e-9; pv = o.vx
        if o.mode == AUTO: assert s.t - s.lr.t <= .25 + 1e-9 and s.t - s.la.t <= .30 + 1e-9
@test
def CRSF解碼與抗雜訊():
    rnd = random.Random(3); p = crsf.Parser(); n = 0; assert crsf.crc8(b"123456789") == 0xBC      # CRC8/DVB-S2 標準檢查值
    sent = []; late = 0; good = 0
    for _ in range(3000):
        ch = [rnd.randint(172, 1811) for _ in range(16)]; b = bytearray(crsf.pack(ch)); hurt = rnd.random() < .2; sent.append(ch); good += not hurt
        if hurt: b[rnd.randrange(2, 26)] ^= 1 << rnd.randrange(8)
        for x in b:
            for g in p.feed(bytes([x])):
                assert g in sent[-6:], "解出沒送過的內容，或太舊"; late = max(late, len(sent) - 1 - max(k for k in range(len(sent)) if sent[k] == g)); n += 1
    print("   CRSF：好封包 %d，解出 %d，最多晚 %d 筆" % (good, n, late)); assert n >= .97 * good and late <= 3, (n, good, late)
    ch = [992] * 16; ch[1] = 1811; ch[4] = 1811; ch[5] = 1811; r = crsf.to_rc(ch, 1.); assert r.vx == 1 and r.arm and not r.kill and not r.stop and r.limit == 1
@test
def 停車定點會拉回且不亂出力():
    import pilot
    p = pilot.Pilot(); O = lambda vx=0., tq=True: Out(HOLD, vx, 0., .45, tq, ""); t = x = 0.
    for _ in range(500): t += .02; c = p.park(t, O(), .08 + c if _ else .08); x += (.08 + c) * .02; assert abs(c) <= p.VH      # 有一個固定 8 cm/s 的下滑
    assert abs(x) < .12 and abs(.08 + c) < .01, (x, c)                             # 10 秒後停在原地附近（不修正會滑 80 cm）
    assert p.park(t + .02, O(.3), .3) == 0 and p.x is None                         # 有走動指令就不介入
    assert p.park(t + .04, O(0., False), .3) == 0 and p.park(t + .06, O(), None) == 0 and p.park(t + .08, O(), float("nan")) == 0      # 沒扭力、沒里程、壞數值都不介入
    p = pilot.Pilot(); t = 0.
    for _ in range(100): t += .02; assert p.park(t, O(), 1.) <= 0 and (p.x is None or abs(p.x) <= p.ZH)      # 被推走時會重新定點，不會越拉越用力

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); bad = 0
    for f in T:
        try: f(); print("通過", f.__name__)
        except AssertionError as e: bad += 1; import traceback; print("失敗", f.__name__, e, traceback.extract_tb(e.__traceback__)[-1].lineno)
    print("合計 %d，失敗 %d" % (len(T), bad)); sys.exit(bad > 0)
