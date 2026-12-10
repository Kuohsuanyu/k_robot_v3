"""雙足輪式機器人 v1 — 共用參數 (2x RobStride 04 髖/膝 + 1x RobStride 03 輪, 每腿 3 DOF, 共 6 DOF)

參考架構: RAIWAY (Fig.2) 平行四連桿膝驅動、20 吋輪、膝蓋朝後。
差異 (實際可做): RS04 不是中空軸, 膝馬達無法放在髖馬達內側再穿出去 →
    髖 RS04 裝在機身內 (前面鎖機身側板), 膝 RS04 同軸放在大腿外側,
    用背面 10-M4 鎖在「膝馬達支架」上, 支架再用 3 根支柱鎖回機身側板。
    曲柄夾在大腿與膝馬達之間 → 平行四連桿成立, 膝馬達質量仍在髖軸上。
輪: 自製花鼓直接鎖 RS03 輸出盤 (6-M4 + 3xD4 銷), 編 20" ISO-406 輪框 (28H, 2-cross)。

座標 (= URDF base_link): 原點 = 兩髖軸中點, +X 前, +Y 左, +Z 上, 單位 mm。
腿平面局部座標 (建模用): X = 前, Y = 下 (= -Z 機器人), Z = 往外 (= +Y 機器人, 左腿)
    放到機器人座標: Rot(-90,0,0); 右腿 = 左腿對 XZ 平面鏡像。
    連桿在 0 度時指向 +Y(下); 繞局部 Z 轉 theta = 繞機器人 +Y 轉 theta (正 = 往後擺)。

左腿側向堆疊 (y_rel = 距機身側板外表面, 往外為正; y_abs = Y_SIDE + y_rel):
    機身側板 ................ -6 .. 0     (髖 RS04 前面貼側板內面, 本體在機身內)
    大腿凸台 (穿過側板孔) .... -6 .. 1.5
    大腿板 .................. 1.5 .. 13.5
    連桿 (coupler) .......... 20 .. 30
    曲柄臂 / 小腿板 ......... 32 .. 40 / 32 .. 44
    曲柄凸台 ................ 40 .. 43   (鎖膝 RS04 輸出盤, 輸出面朝內)
    膝 RS04 ................. 43 .. 95.2 (背面固定面 82)
    膝馬達支架 .............. 82 .. 90
    RS03 支柱 ............... 44 .. 103.1 (小腿外面 → 輪馬達固定環)
    RS03 .................... 49 .. 105.6 (前耳面 103.1, 輸出面 105.6, 輸出朝外)
    輪馬達固定環 ............ 103.1 .. 111.1
    花鼓 .................... 105.6 .. 176  (輻條凸緣中心 117 / 173)
    輪胎中心面 .............. 145
"""

import math

# ---------------------------------------------------------------- 馬達 (官方手冊 1.1 + 官方 STEP 量測)
# RobStride 04: 120 N.m 峰值 / 40 額定, 200 rpm 空載, 1.42 kg, 減速比 9
# SIMPLE STEP 座標: 軸 +Z 由輸出往後; 前面(輸出面) z=0, 背面固定面 z=39, 尾蓋 D94 到 z=52.2
RS04_D = 120.0
RS04_FRONT_TO_REAR = 39.0
RS04_LEN = 52.2
RS04_CAP_D = 94.0
RS04_MOUNT_PCD = 106.0            # 前面 10-M4 深5 / 背面 10-M4 深6, 都在 D106
RS04_MOUNT_N = 10
RS04_MOUNT_A0 = 21.0              # 角度 21 + 36k (官方 STEP)
RS04_DOWEL_PCD = 106.0            # 前面 2-D5 定位孔 @ 3 / 183 deg
RS04_OUT_D = 60.5                 # 輸出盤 (與外殼前面齊平)
RS04_STATIC_R = 32.5              # 外殼靜止環內緣 → 固定板孔要 > D65
RS04_OUT_PCD = 36.0               # 9 螺孔 (SIMPLE STEP 為 D4 孔深 7.5) @ 銷位置 +30k
RS04_OUT_PIN_PCD = 36.0           # 3-D6 銷, 凸出 3 (SIMPLE STEP 實測: PCD36, 輸出盤面比外殼前面凸出 0.5)
                                  # STEP 原始角度 60+120k; 輸出盤會轉, 零件端統一用 15+120k (只差相位)
RS04_OUT_PIN_A = [15.0 + 120 * k for k in range(3)]
RS04_OUT_SCREW_A = [a for a in (15.0 + 30 * k for k in range(12)) if a not in RS04_OUT_PIN_A]
RS04_PIN_PROTRUDE = 3.5
RS04_MASS = 1.42

# RobStride 03: 60 N.m 峰值 / 20 額定, 195 rpm 空載, 0.88 kg, 減速比 9
# SIMPLE STEP 座標: 輸出面 z=-2.5, 前耳面 z=0 (D70 定位凸台高 2.5), 後肩 z=39.5, 尾蓋 D79.5 到 z=54.1
RS03_OUT_Z = -2.5
RS03_LEN = 54.1                   # 前耳面 → 尾蓋
RS03_PILOT_D = 70.0               # 0/-0.1 → 固定環孔 D70 H7
RS03_EAR_PCD = 98.0               # 前耳 8-M4 深8 @ 22.5+45k
RS03_EAR_A = [22.5 + 45 * k for k in range(8)]
RS03_MAX_R = 50.9                 # 含前耳與接頭凸塊 (+X)
RS03_OUT_D = 47.0
RS03_OUT_PCD = 30.36              # 6-M4 深6 @ 0+60k, 3-D4 銷孔深7 @ 30+120k
RS03_OUT_SCREW_A = [60.0 * k for k in range(6)]
RS03_OUT_PIN_A = [30.0 + 120 * k for k in range(3)]
RS03_MASS = 0.88

# ---------------------------------------------------------------- 腿幾何 (沿用 RAIWAY Fig.2)
L_THIGH = 320.0                   # 髖軸 → 膝軸
L_SHANK = 320.0                   # 膝軸 → 輪軸
R_CRANK = 55.0                    # 曲柄 = 搖桿 (RAIWAY 推估 45, 加大以降低連桿力)
PSI0_DEG = 187.8                  # 搖桿方向 = 小腿方向 + PSI0 → 曲柄/大腿夾角在 33..147 度 (避開死點)
TIRE_R = 254.0                    # 20 x 1.95 (ISO 406), 外徑 508
TIRE_W = 50.0
D_MIN = 140.0                     # 髖軸 → 輪軸 最短 (蹲最低, 髖高 394)
D_MAX = 600.0                     # 最長 (髖高 854)
D_NOM = 334.0                     # 標準站姿 (髖高 588 = RAIWAY)

# ---------------------------------------------------------------- 機身
# 2026-12-09 改: 4 支 3030x500 鋁擠直立當四角立柱 (不切), 類 RAIWAY 直立長方箱; 寬 400 → 輪距 ~722
BODY_W = 400.0                    # 側板外表面距離 (舊版 290)
BODY_D = 240.0                    # 前後
BODY_Z0 = -85.0                   # 相對髖軸
BODY_Z1 = 420.0                   # (舊版 315) 側板頂; 實際頂板 5mm 在 417..422, 握把頂 472
Y_SIDE = BODY_W / 2               # 200 (舊版 145)
SIDE_T = 6.0                      # 6061-T6 側板 (承受髖馬達)
PANEL_T = 2.0                     # 前後蓋板
TB_T = 3.0                        # 上下板
EXTR = 30.0                       # 3030 立柱 L500 x4 (中心 x ±103, 側向 ±179, 高 -83..417) ; 無橫樑. 層板 body_shelf 3mm 在 y 247..250, 4 個 3030 角碼鎖立柱 (可整片抽出檢修); 前板 body_panel_front 有 RealSense 窗 94x29 (中心高 370), 後板 body_panel_fb 無孔

# ---------------------------------------------------------------- 側向堆疊 (y_rel, 見檔頭)
Y_HIP_OUT = -SIDE_T               # 髖 RS04 輸出面 / 前面
Y_THIGH_IN = 1.5
THIGH_T = 12.0
Y_THIGH_OUT = Y_THIGH_IN + THIGH_T            # 13.5
Y_COUP_IN = 20.0
COUP_T = 10.0
Y_COUP_OUT = Y_COUP_IN + COUP_T               # 30
Y_CRANK_IN = 32.0
CRANK_T = 8.0
CRANK_BOSS_H = 3.0
Y_KNEE_OUT = Y_CRANK_IN + CRANK_T + CRANK_BOSS_H   # 43  膝 RS04 輸出面
Y_YOKE_IN = Y_KNEE_OUT + RS04_FRONT_TO_REAR         # 82
YOKE_T = 8.0
Y_SHANK_IN = 32.0
SHANK_T = 12.0
Y_SHANK_OUT = Y_SHANK_IN + SHANK_T            # 44
RS03_REAR_GAP = 5.0
Y_RS03_EAR = Y_SHANK_OUT + RS03_REAR_GAP + RS03_LEN   # 103.1
Y_RS03_OUT = Y_RS03_EAR - RS03_OUT_Z                 # 105.6
RING_T = 8.0                      # 固定環 (外側面 M4/M5 沉頭)
# 輪模組 (2026-12-08 改): RS03 → 7075 碟片轉接座 → 160 mm 6 孔多孔碟片 → 現成 20" 碟煞前花鼓 (6 孔)
ADP_BOSS_D, ADP_BOSS_T = 64.0, 7.5   # 轉接座凸台 (伸進固定環 D70 內孔, 與法蘭間隙 2)
ADP_FLANGE_D, ADP_FLANGE_T = 156.0, 6.0
ADP_POCKET_D, ADP_POCKET_DEPTH = 38.0, 9.0   # 中央凹槽 = RS03 6xM4 頭部
ADP_ROTOR_BOLT_R = 70.0           # 12xM5 攻牙 (15+30k°), 碟片從輪側鎖入
ROTOR_T, ROTOR_OD = 1.8, 160.0    # 現成碟片; 定案版換 6~8 mm 7075 碟形板
HUB_ROTOR_TO_FL1 = 11.4           # 花鼓碟片座面 → 第一輻條凸緣 (以實物量測更新)
HUB_FLANGE_SPACING = 56.0
Y_WHEEL = Y_RS03_OUT + ADP_BOSS_T + ADP_FLANGE_T + ROTOR_T + HUB_ROTOR_TO_FL1 + HUB_FLANGE_SPACING / 2   # 160.3 (舊版 145)

# ---------------------------------------------------------------- 零件尺寸
THIGH_R_HIP = 40.0
THIGH_R_KNEE = 26.0
THIGH_BOSS_D = 58.0
SIDE_BORE_D = 68.0
CRANK_R_HUB = 34.0
CRANK_R_TIP = 14.0
COUP_W = 24.0
SHANK_R_KNEE = 26.0
SHANK_R_ROCKER = 14.0
SHANK_R_FOOT = 70.0
SHANK_BOSS_D = 46.0
SHANK_BOSS_H = 4.0                # 小腿外側的膝軸承凸台
KNEE_SHAFT_D = 20.0
BRG_KNEE = (20.0, 32.0, 7.0)      # 6804-2RS x2
BRG_PIN = (10.0, 19.0, 5.0)       # 6800-2RS x2 (每個連桿孔)
PIN_D = 10.0
RS03_SO_R = 58.0                  # 輪馬達支柱半徑 (0/90/180/270, 在前耳之間)
RS03_SO_D = 14.0
YOKE_SO_R = 88.0                  # 膝支架支柱 (機器人 x-z 平面角度, 由 +X 往 +Z)
YOKE_SO_A = [60.0, 15.0, -30.0]
YOKE_SO_D = 20.0
YOKE_RING_R = 66.0
RING_R = 70.0
HUB_SPOKE_FL_D = 72.0             # 花鼓外殼包絡 (hub_disc_front_env)
SPOKES = 28
RIM_BSD = 406.0
RIM_ERD = 390.0
RIM_W = 25.0
SPOKE_D = 2.0

# ---------------------------------------------------------------- 標準件
M4_CLR, M5_CLR, M6_CLR = 4.5, 5.5, 6.6
M4_HEAD_D, M5_HEAD_D, M6_HEAD_D = 7.5, 9.0, 11.0
M4_CSK_D = 8.96                   # ISO 10642 M4

# ---------------------------------------------------------------- 密度 g/mm3
RHO_AL = 2.70e-3
RHO_ST = 7.85e-3


def polar(r, deg):
    return (r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg)))
