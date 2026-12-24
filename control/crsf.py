# CRSF（ExpressLRS／Crossfire 接收機）解碼 → arbiter.Rc。純 Python，吃任何 bytes 來源（序列埠、UDP、檔案）
# 訊框：[位址][長度][型別][內容…][CRC8]；CRC 多項式 0xD5，範圍是「型別＋內容」。0x16＝16 個 11 位元通道。
from arbiter import Rc
ADDR, RC_TYPE = (0xC8, 0xEE, 0xEA, 0xEC), 0x16
LO, MID, HI = 172, 992, 1811


def crc8(b):
    c = 0
    for x in b:
        c ^= x
        for _ in range(8): c = ((c << 1) ^ 0xD5) & 0xFF if c & 0x80 else (c << 1) & 0xFF
    return c


def pack(ch, addr=0xC8):
    n = 0
    for i, v in enumerate(ch): n |= (int(v) & 0x7FF) << (11 * i)
    p = bytes([RC_TYPE]) + n.to_bytes(22, "little"); return bytes([addr, len(p) + 1]) + p + bytes([crc8(p)])


class Parser:
    def __init__(s): s.b = bytearray(); s.bad = 0
    def feed(s, data):
        """丟進收到的位元組，回傳解出的通道清單（可能 0～多組）。錯位或雜訊會自動重新對齊"""
        s.b += data; out = []
        while len(s.b) >= 2:
            if s.b[0] not in ADDR or not 2 <= s.b[1] <= 62: del s.b[0]; continue
            n = s.b[1] + 2
            if len(s.b) < n: break
            f = bytes(s.b[:n])
            if crc8(f[2:-1]) != f[-1]: s.bad += 1; del s.b[0]; continue
            del s.b[:n]
            if f[2] == RC_TYPE and n == 26: v = int.from_bytes(f[3:25], "little"); out.append([(v >> (11 * i)) & 0x7FF for i in range(16)])
        return out


# 通道對照（可依遙控器設定改）：左右手模式 2，右搖桿前後＝速度、左右＝轉向
MAP = dict(wz=0, vx=1, height=2, limit=5, arm=4, mode=6, kill=7, resume=8)
def axis(v): return min(max((v - MID) / (HI - MID if v > MID else MID - LO), -1.), 1.)
def to_rc(ch, t, m=MAP):
    """mode 是三段開關：低＝停住，中＝手動，高＝手動或自動（按 resume 進自動）"""
    a = {k: axis(ch[i]) for k, i in m.items()}; on = lambda k: a[k] > .3
    return Rc(t=t, vx=a["vx"], wz=-a["wz"], height=a["height"], limit=(a["limit"] + 1) / 2, arm=on("arm"), kill=on("kill"), stop=a["mode"] < -.3, resume=on("resume") and a["mode"] > .3)
