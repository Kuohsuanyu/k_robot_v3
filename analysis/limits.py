# 物理極限估算：純滾動上階（靜態）、斜坡、垂直起跳。（MuJoCo 環境） 執行
import sys, math, json, os; import numpy as np; sys.stdout.reconfigure(encoding="utf-8")
R, L, M, g = .254, .32, 30.39, 9.81; W = M * g; RPM = 2 * math.pi / 60; PK, W1, W0 = 96., 167 * RPM, 200 * RPM; TR = 40.; out = {}
print("一、純滾動上單階（靜態）：輪子只剩階緣一個接觸點時，合力必須鉛直，所需摩擦 μ=tanθ，cosθ=(R−h)/R；所需總輪扭力=W·R·sinθ")
for h in (.02, .04, .06, .08, .10, .13, .17, .20): th = math.acos((R - h) / R); out["step%.2f" % h] = (math.tan(th), W * R * math.sin(th) / 2); print("  階高 %2.0f cm：需 μ ≥ %.2f，每輪 %.0f N·m（80%% 上限 48）" % (h * 100, math.tan(th), W * R * math.sin(th) / 2))
for mu in (.8, .9, 1., 1.3): print("  μ=%.1f 時靜態可滾上的最高階 = %.1f cm" % (mu, 100 * R * (1 - math.cos(math.atan(mu)))))
print("二、斜坡：μ ≥ tanθ；每輪扭力 = W·R·sinθ/2")
for a in (30, 35, 45, 60): t = math.radians(a); print("  %d°：μ ≥ %.2f，每輪 %.0f N·m（額定 20、80%% 峰值 48）" % (a, math.tan(t), W * R * math.sin(t) / 2))
print("三、雙腿同時起跳（膝 80% 峰值、含扭力-轉速限制，髖不出力、質量集中在機身的簡化模型）")
hh, v, dt = .26, 0., 1e-4; tm = 0
while hh < .60:
    c = hh / (2 * L); s = math.sqrt(1 - c * c); kv = v / (L * s); tau = PK if kv < W1 else max(0, PK * (W0 - kv) / (W0 - W1)); F = 2 * tau / (L * s); a = F / M - g; v += a * dt; hh += v * dt; tm += dt
    if v < 0: break
print("  從 26 cm 推到 60 cm：%.2f s，離地速度 %.2f m/s → 質心再升 %.0f cm，加上收腿最多可再讓輪子多抬 %.0f cm" % (tm, v, 50 * v * v / g, 100 * (hh - .26)))
print("四、單腳支撐時往側邊倒的時間常數：輪距半寬 0.276 m、質心高約 0.75 m")
z, d = .75, .2764; w = math.sqrt(g / z)
for T in (.1, .2, .3): print("  單腳支撐 %.1f s 後，質心側移 %.1f cm、側傾約 %.0f°" % (T, 100 * d * (math.cosh(w * T) - 1), math.degrees(d * (math.cosh(w * T) - 1) / z)))
print("五、踏面能不能停輪：輪子停在踏面上、不碰到下一階立面，需要踏面深 ≥ √(R²−(R−h)²)")
for nm, h, b in (("30°", .17, .29), ("45°", .17, .17), ("60°", .17, .10)): x = math.sqrt(R * R - (R - h) ** 2); print("  樓梯 %s（%.0f/%.0f cm）：輪緣碰到下一階緣時輪心離立面 %.0f cm；%s" % (nm, h * 100, b * 100, x * 100, "踏面夠，輪子可平放在踏面（餘裕 %.0f cm）" % (100 * (b - x)) if b > x else "踏面不夠，輪子放不平，只能卡在兩個階緣上"))
