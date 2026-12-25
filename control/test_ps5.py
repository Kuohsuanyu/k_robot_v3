# PS5 手把測試（不需要手把、不會動馬達）：python test_ps5.py
import random, struct, sys, zlib
from arbiter import *
from pilot import Pilot
import ps5
T = []
def test(f): T.append(f); return f
def raw(vx=0., wz=0., b1=0, b2=0, hat=8, bt=True):
    """做一筆和真手把相同格式的報告"""
    c = lambda x: min(max(round(128 + 127 * x), 0), 255); d = bytes([128, c(-vx), c(-wz), 128, 0, 0, 0, hat | b1, b2, 0])
    if not bt: return (b"\x01" + d).ljust(64, b"\0")
    p = (b"\x31\x01" + d).ljust(74, b"\0"); return p + struct.pack("<I", zlib.crc32(b"\xa1" + p))
class Sim:
    def __init__(s): s.j = ps5.Ps5(); s.p = Pilot(); s.t = 100.; s.nav = False
    def run(s, sec, link=True, **k):
        o = []
        for i in range(round(sec / .004)):                 # 手把 250 Hz、控制 50 Hz
            s.t += .004
            if link: s.j.put(s.t, raw(**k))
            if i % 5 == 4:
                if s.nav: s.p.nav(s.t, .5, 0.)
                o.append(s.p.tick(s.t, rc=s.j.rc())[0])
        return o
    def ready(s): s.run(.5); s.run(1.1, b2=ps5.OPTIONS); assert s.run(.1)[-1].mode == HOLD; return s
    def drive(s, **k): s.ready(); s.run(.1, b2=ps5.L1); return s.run(1., b2=ps5.L1, **k)

@test
def 解碼USB和藍牙():
    for bt in (0, 1): assert ps5.decode(raw(1., -1., ps5.CIRCLE, ps5.L1, bt=bt)) == (128, 1, 255, 128, 0x48, 1)
    b = bytearray(raw()); b[5] ^= 1; assert ps5.decode(bytes(b)) is None and ps5.decode(b"") is None and ps5.decode(b"\x01" + bytes(9)) is None
@test
def 方向正確且限速三成():
    s = Sim(); o = s.drive(vx=1.); assert o[-1].mode == MANUAL and abs(o[-1].vx - .3) < 1e-6, o[-1]
    s = Sim(); assert s.drive(wz=1.)[-1].wz > .29 and Sim().drive(vx=-1.)[-1].vx < -.29      # 右搖桿往左＝左轉（正）
@test
def 沒解鎖不出力(): s = Sim(); assert not any(o.torque for o in s.run(1., vx=1., b2=ps5.L1))
@test
def 短按Options不解鎖(): s = Sim(); s.run(.5); s.run(.5, b2=ps5.OPTIONS); assert not s.run(.1)[-1].torque
@test
def 連線時就按著Options不解鎖(): s = Sim(); assert not s.run(3., b2=ps5.OPTIONS)[-1].torque
@test
def 搖桿沒回中不解鎖(): s = Sim(); s.run(.5); s.run(2., vx=.8, b2=ps5.OPTIONS); assert not s.run(.5)[-1].torque
@test
def 沒按L1推搖桿不動(): s = Sim().ready(); assert all(o.vx == 0 and o.mode == HOLD for o in s.run(1., vx=1.))
@test
def 先推搖桿再按L1不會衝(): s = Sim().ready(); s.run(.3, vx=1.); assert all(o.vx == 0 for o in s.run(1., vx=1., b2=ps5.L1))
@test
def 放開L1會停且保持平衡(): s = Sim(); s.drive(vx=1.); o = s.run(.4, vx=1.); assert o[0].mode == HOLD and o[-1].vx == 0 and all(x.torque for x in o)
@test
def 斷線會停且保持平衡():
    s = Sim(); s.drive(vx=1.); o = s.run(1., link=False); assert o[-1].mode == HOLD and o[-1].vx == 0 and all(x.torque for x in o)
    assert next(i for i, x in enumerate(o) if x.mode == HOLD) * .02 <= .28
@test
def 推住不動不算斷線(): s = Sim(); s.drive(vx=.7); assert all(o.mode == MANUAL for o in s.run(5., vx=.7, b2=ps5.L1))
@test
def 重連後要重按L1():
    s = Sim(); s.drive(vx=1.); s.run(1., link=False); assert all(o.vx == 0 and o.torque for o in s.run(1., vx=1., b2=ps5.L1))
    s.run(.4); s.run(.1, b2=ps5.L1); assert s.run(1., vx=1., b2=ps5.L1)[-1].vx > .29
@test
def 圓圈立即斷電且要重新解鎖():
    s = Sim(); s.drive(vx=1.); s.t += .004; s.j.put(s.t, raw(b1=ps5.CIRCLE)); o = s.run(1.)      # 只按 4 ms 也要有效
    assert o[0].mode == KILL and not any(x.torque for x in o); s.run(1.1, b2=ps5.OPTIONS); assert s.run(.1)[-1].mode == HOLD
@test
def 十字鍵調整有上下限():
    s = Sim().ready()
    for _ in range(20): s.run(.04, hat=2); s.run(.04)
    assert s.j.m.limit == 1.
    for _ in range(20): s.run(.04, hat=6); s.run(.04); s.run(.04, hat=4); s.run(.04)
    assert s.j.m.limit == .1 and s.j.m.height == -1. and abs(s.run(1.)[-1].h - .42) < 1e-6
@test
def 自動要按住L1加三角形():
    s = Sim().ready(); s.nav = True; s.run(.3, b1=ps5.TRI); assert s.run(.1)[-1].mode == HOLD
    s.run(.1, b2=ps5.L1); s.run(.1, b2=ps5.L1, b1=ps5.TRI); o = s.run(1., b2=ps5.L1)[-1]; assert o.mode == AUTO and abs(o.vx - .3) < 1e-6, o
    assert s.run(.1)[0].mode == HOLD
@test
def 亂按二十分鐘():
    random.seed(1); s = Sim(); pv = 0.; prev = None
    for _ in range(2400):
        k = dict(vx=random.choice((0, 0, random.uniform(-1, 1))), wz=random.choice((0, random.uniform(-1, 1))), b1=random.choice((0,) * 12 + (ps5.TRI, ps5.CIRCLE)), b2=random.choice((0, ps5.L1, ps5.L1, ps5.OPTIONS)), hat=random.choice((8, 8, 0, 2, 4, 6)), link=random.random() > .1)
        for o in s.run(random.choice((.1, .5, 1.2 if k["b2"] == ps5.OPTIONS else .3)), **k):
            assert abs(o.vx) <= 1 and abs(o.wz) <= 1 and .42 <= o.h <= .54 and (not o.torque or abs(o.vx - pv) <= .0401)
            if k["link"] and k["b1"] == ps5.CIRCLE: assert not o.torque
            if not k["b2"] & ps5.L1 and k["link"]: assert o.mode not in (MANUAL, AUTO)
            pv = o.vx

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); bad = 0
    for f in T:
        try: f(); print("通過", f.__name__)
        except AssertionError as e: bad += 1; import traceback; print("失敗", f.__name__, e, traceback.extract_tb(e.__traceback__)[-1].lineno)
    print("合計 %d，失敗 %d" % (len(T), bad)); sys.exit(bad > 0)
