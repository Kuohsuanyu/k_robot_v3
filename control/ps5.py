# PS5 手把（DualSense）→ arbiter.Rc。只用標準函式庫；讀 Linux 的 hidraw，藍牙和 USB 都可以。
# 為什麼不用 /dev/input：那裡只在「數值有變」時才送資料，搖桿推住不動和斷線看起來一樣。
# 原始報告會持續送，所以「超過 0.25 秒沒收到」就是真的斷線（arbiter 的 rc_lost），不會沿用舊的搖桿位置。
#
# 直接執行 python3 ps5.py 只顯示狀態，不會送任何馬達指令。
import os, sys, threading, time, zlib
from arbiter import Rc

VENDOR, PRODUCTS = 0x054C, (0x0CE6, 0x0DF2)             # DualSense、DualSense Edge
SQ, CROSS, CIRCLE, TRI = 0x10, 0x20, 0x40, 0x80         # 第 1 組按鍵（低 4 位元是十字鍵 0～7，8＝沒按）
L1, OPTIONS = 0x01, 0x20                                # 第 2 組按鍵
CENTER, HOLD_S = .15, 1.0                               # 搖桿回中範圍；Options 要按住的秒數


def decode(b):
    """一筆原始報告 → (左X, 左Y, 右X, 右Y, 按鍵1, 按鍵2)；不是完整或 CRC 不對就回傳 None"""
    if len(b) >= 64 and b[0] == 0x01: d = b[1:]                                              # USB
    elif len(b) >= 78 and b[0] == 0x31:                                                      # 藍牙完整模式，有 CRC32
        if zlib.crc32(b"\xa1" + b[:74]) != int.from_bytes(b[74:78], "little"): return None
        d = b[2:]
    else: return None
    return d[0], d[1], d[2], d[3], d[7], d[8]


def ax(v): return min(max((v - 128) / 127, -1.), 1.)


class Mapper:
    """按鍵規則。每一筆報告都要餵進來，短按才不會漏掉"""
    def __init__(s): s.limit, s.height = .3, 0.; s.armed = False; s.reset()
    def reset(s):
        """剛連上或重新連上：安全鍵要放開再按、Options 重新計時。解鎖狀態不變（斷線時機器人仍在平衡，不能因此斷電）"""
        s.live = False; s.l1 = True; s.hat = 8; s.t0 = None; s.done = True
    def feed(s, t, r):
        lx, ly, rx, ry, b1, b2 = r; vx, wz = -ax(ly), -ax(rx); mid = max(abs(vx), abs(wz)) < CENTER
        kill, l1, hat = bool(b1 & CIRCLE), bool(b2 & L1), b1 & 15
        # 安全鍵：按住 L1 才會動。按下 L1 時搖桿要在中間，否則會突然衝出去
        s.live = l1 and (s.live or (not s.l1 and mid)); s.l1 = l1
        # Options 按住 1 秒：解鎖（搖桿要在中間）；再按住 1 秒：上鎖
        if not b2 & OPTIONS: s.t0, s.done = None, False
        elif s.t0 is None: s.t0 = t
        elif not s.done and t - s.t0 >= HOLD_S:
            s.done = True
            if s.armed or mid: s.armed = not s.armed
        if kill: s.armed = False                           # 斷電後一定要重新解鎖
        if hat != s.hat:                                   # 十字鍵：上下＝高度，左右＝速度上限
            if hat in (0, 4): s.height = min(max(s.height + (.25 if hat == 0 else -.25), -1.), 1.)
            if hat in (2, 6): s.limit = min(max(round(s.limit + (.1 if hat == 2 else -.1), 1), .1), 1.)
            s.hat = hat
        return Rc(t=t, vx=vx if s.live else 0., wz=wz if s.live else 0., height=s.height, limit=s.limit, arm=s.armed, kill=kill, stop=not s.live, resume=s.live and bool(b1 & TRI))


def find(root="/sys/class/hidraw"):
    """找出手把的 /dev/hidrawN；找不到回傳 None"""
    for n in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        try:
            for l in open(f"{root}/{n}/device/uevent"):
                if l.startswith("HID_ID="):
                    _, v, p = (int(x, 16) for x in l.strip()[7:].split(":"))
                    if v == VENDOR and p in PRODUCTS: return "/dev/" + n
        except (OSError, ValueError): pass
    return None


class Ps5:
    """背景讀手把，斷線會自動重連，不會卡住控制迴圈。控制迴圈每 20 ms 呼叫 rc()，時間一律用 time.monotonic()"""
    GAP = .25                                              # 這麼久沒資料就當成斷線
    def __init__(s): s.m = Mapper(); s.lock = threading.Lock(); s.last = Rc(); s.kill = s.res = False; s.err = "還沒找到手把"; s.n = 0
    def start(s): threading.Thread(target=s._run, daemon=True).start(); return s
    def put(s, t, raw):
        r = decode(raw)
        if r is None: return False
        with s.lock:
            if t - s.last.t > s.GAP: s.m.reset()
            s.last = s.m.feed(t, r); s.kill |= s.last.kill; s.res |= s.last.resume; s.n += 1
        return True
    def rc(s):
        """最近一筆狀態。兩次呼叫之間按過的 ○ 和 △ 都會保留，不會漏"""
        with s.lock:
            o = Rc(**vars(s.last)); o.kill |= s.kill; o.resume |= s.res; s.kill = s.res = False; return o
    def _run(s):
        while True:
            fd = None
            try:
                p = find()
                if p is None: s.err = "還沒找到手把"
                else: fd = os.open(p, os.O_RDWR | os.O_NONBLOCK); s._read(fd)
            except PermissionError: s.err = "沒有讀取權限，請先安裝 70-ps5.rules"
            except OSError as e: s.err = f"手把斷線：{e.strerror}"
            finally:
                if fd is not None: os.close(fd)
            time.sleep(.5)
    def _read(s, fd):
        import fcntl, select
        # 藍牙一開始只送精簡報告；讀一次校正資料（feature 0x05，41 位元組）就會切換成完整報告
        full = bytearray(41); full[0] = 0x05; fcntl.ioctl(fd, (3 << 30) | (41 << 16) | (ord("H") << 8) | 7, full)
        while True:
            if not select.select([fd], [], [], 1.)[0]: s.err = "手把沒有送資料"; return
            if s.put(time.monotonic(), os.read(fd, 128)): s.err = ""


if __name__ == "__main__":
    if not sys.platform.startswith("linux"): sys.exit("要在 Jetson（Linux）上執行")
    from pilot import Pilot
    j, p = Ps5().start(), Pilot(); print("只顯示狀態，不會動馬達。Ctrl+C 結束")
    try:
        while True:
            t = time.monotonic(); r = j.rc(); o, _ = p.tick(t, rc=r)
            print(f"\r{o.mode:6} 速度 {o.vx:+.2f} m/s  轉向 {o.wz:+.2f}  高度 {o.h*100:.0f} cm  上限 {r.limit:.0%}  出力 {'開' if o.torque else '關'}  {o.why} {j.err}\033[K", end="", flush=True); time.sleep(.02)
    except KeyboardInterrupt: print()
