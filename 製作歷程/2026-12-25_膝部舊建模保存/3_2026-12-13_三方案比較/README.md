# 雙足輪式 v1｜膝助力三方案比較

**已自測，待獨立審查。** 概念選型，供確認方向。數值為離線計算或前案模擬，實機未驗證。

自行車後避震只有 65 mm 行程，卻要照顧約 114° 的膝角。原版固定眼座在工作區實際走約 41 mm，除以 114°（約 1.99 rad），平均有效力臂約 21 mm。力臂短，就要讓避震器在深蹲處推到約 1.4 kN。這股力幾乎全進膝軸的受力路徑，還和偏在外側的輪力一起撬動相距僅約 9 mm 的兩顆軸承。第 3 版現況 6804 在 152° 自重檢查的最低靜安全係數 s₀ 約 **0.35**。

**建議先畫方案 03 的髖端曲柄與外支承，並同步重做膝轂承載分配。** 曲柄助力在馬達端分擔扭力，保留小腿原有受力路徑。同輪力下膝樞軸和連桿負荷維持基準，因此膝軸本來的承載缺口仍要處理。若髖端的同軸傳動或外支承裝不下，方案 01 有較完整的既有模擬，可作為備案。方案 02 的壓縮速度額定與落地壽命待確認，現階段僅評估低速助力。

共用目標為原模型自重需求的 **65%**。431 / 700 / 800 mm 分別約為 148 / 92 / 63°。膝工作角 37.8–152°，157.8° 只用來檢查機械限位行程。500 N 是日常輪力設計情境，1000 N 是過載判定與壓力測試情境。自重模型每輪淨力 114.54 N，扣除小腿與車輪自重。

<!-- metrics -->

## 01｜自行車氣壓後避震 230×65

沿用前案第 3 版固定眼座、81.0 psi 與雙 SKF HK 2010。支承中心 y37/47 mm，每顆 C₀ 8.5 kN，軸滾道需 ≥58 HRC 並研磨，另設止推。約 0.61 kg/腿含膝轂改件。避震外緣 y110 mm，相對小腿板 y44 凸出 66 mm。前案簡化側向間隙 1 mm，限位觸底餘量 2.4 mm。

前案 MuJoCo 主案依序下 25 / 25 / 20 / 15 / 25 cm 跳躍指令。下列最壞值出自不同跳，不是同一次落地。

| 最壞值 | 對應跳高 | results.json 欄位（`bike.landing.runs["主案 81 psi n1.3 c1000"].worst`） |
|---|---|---|
| 首次落地 B 案 s₀ 最低 0.96（2 ms 瞬時） | 25 cm，第 5 跳 | `["s0/首次"]` |
| 首次落地 20 ms 單輪力最高 572 N | 25 cm，第 2 跳 | `["fn20/首次"]` |
| 再落地 B 案 s₀ 最低 0.67（2 ms 瞬時） | 15 cm，第 4 跳 | `["s0/再落地"]` |
| 再落地 20 ms 單輪力最高 1165 N | 15 cm，第 4 跳 | `["fn20/再落地"]` |
| 再落地避震器力峰值 1373 N | 15 cm，第 4 跳 | `["F/再落地"]` |
| 名目力峰 1183 N | 準靜態膝角掃描，無跳高 | `bike.peak` |
| 充氣 +10% 且 35 °C 限位掃描峰值 1398 N | 準靜態膝角掃描，無跳高 | `bike.worst` |

逐跳矩陣、各對照組與本輪補算的靜力工況見「01 工況矩陣」。700 mm 靜力 500 / 1000 N 的 s₀ 為 1.86 / 0.95（`bike.static.matrix["500/700 mm/靜力"]`、`["1000/700 mm/靜力"]`），152° 的 500 N 快速壓縮 s₀ 為 0.56（`["500/152°/快速"]`），兩者前案都沒有存檔，本輪補算。700 mm 靜力 500 N 這格要求膝馬達超過 96 N·m，只當上限。步長減半（1 ms）組的再落地 s₀ 最低 0.60，出現在 25 cm 第 5 跳，比主案低，所以 2 ms 瞬時最壞值和它對應的跳高都對步長敏感（`bike.landing.runs["主案 步長減半 (1 ms)"].worst["s0/再落地"]`）。3 / 5 / 10 cm 等其他跳高須重跑 MuJoCo 閉迴路，未計算。 第 3 版靜態與落地 · 落地明細

## 02｜跨膝氮氣彈簧

ACE GS-19-150 本體伸長 364 mm。AA 雙眼例品眼距 404 mm、行程 150 mm、Ø19 管、Ø8 桿、500 N F₁，原廠系列上限 700 N。原廠標示漸進 24–35%（F₂/F₁ 約 1.24–1.35），用 1.30 作概念估算。裸件 0.242 kg、€61.46，500 N 雙眼例品 €98.02（2026-12-13 查價，稅運另計）。建模 F₁ 是訂製或降壓目標。Stabilus LIFT-O-MAT DED 097286 可對照 485 mm、200 mm、600 N 與 Ø19 管，須重新配點。 [ACE 原廠規格](https://www.ace-ace.com/com/products/motion-control/industrial-gas-springs-push-type/gs-8-to-gs-70/gs-19/gs-19-150.html) · [雙眼價格](https://www.hinscha.com/en/p/gas-spring-ace-gs-19-150-aa-500n) · [Stabilus 例品](https://stabilus.jwftechnologies.com/products/product_variants/2701-non-locking-gas-spring-w-extension-damping-lift-o-mat-ded-097286)

**落地衝擊**　ACE 公開規格與安裝手冊未提供此料號的允許壓縮速度、衝擊力或力–速曲線。手冊 p.12 性能表只標伸出速度「slow」。GS-19 的 50–700 N 是推力範圍，不能當作落地衝擊額定，兩項列「待確認」。STRACK 一般機構用產品的型錄速度篩選有 0.2 m/s，KALLER 模具規格依型號為 0.5–2.0 m/s，兩者僅用來辨識產品等級。阻尼孔高速流動會提高兩側壓差和壓入力。若進入湍流孔流區，壓差約隨流速平方上升，還受孔徑、單向閥、氣液位置影響。此處欠缺量測，動態峰力、密封溫升、漏氣與壽命均未驗證。 [ACE 安裝手冊](https://www.ace-ace.com/media/msimages/pdf/ACE_GS8-GS70_Operating-Mounting_EN_23_24_0189.pdf) · [STRACK 機構類規格](https://www.strack.de/en/machine-and-fixture-construction/springs/gas-springs/) · [KALLER 模具用安裝規範](https://www.kaller.com/siteassets/support-and-download/documents/standards/ap_t-gasfjaderstandard_2013.pdf#page=6)

**密封壽命**　ACE 手冊 p.12 寫明推力型氣簧以約 70,000–100,000 次完整行程試驗，依型號相當於密封累積行程約 10,000 m，期間壓力損失不超過 5%。惡劣環境與工況會明顯縮短壽命，密封與活塞屬保固排除的耗材。操作溫度 −20～+80 °C。本案每次蹲站的工作行程約 92 mm，短於 150 mm 全行程，次數換算口徑要以原廠書面確認。美版網頁另標約 250,000 循環，試驗條件與歐版手冊未對齊，本報告不採用。選型按供應商書面條件。 [ACE 手冊 p.12](https://www.ace-ace.com/media/msimages/pdf/ACE_GS8-GS70_Operating-Mounting_EN_23_24_0189.pdf#page=12)

桿朝下有利導向密封潤滑並啟用原廠伸出端約 20 mm 緩衝。外部止擋避免氣簧承擔機械限位。模型伸膝端仍約壓縮 49 mm，ACE 手冊要求安裝時避免預載，須取得廠商認可的卸載裝接方案，現有固定眼座的安裝步驟未驗證。落地時可用獨立阻尼承接主能量並限制活塞速度，或用可卸載機構讓氣簧只在低速站立區接合。可調式工業氣簧須另取壓縮速度、能量及循環額定。 [ACE 美國規格](https://www.acecontrols.com/us/products/motion-control/industrial-gas-springs-push-type/gs-8-to-gs-70/gs-19/gs-19-150.html)

## 03｜髖端曲柄與導桿壓縮彈簧

固定端置於大腿上段，導桿另一端推髖端的膝馬達同軸曲柄臂。曲柄與大腿的相對角每屈膝 1° 轉 1°，沿用現有平行四連桿。導桿端要用球面接頭與外支承把側向載荷導回機構，現有馬達尾端沒有直接可用的力輸入點。圖示的外支承與馬達同軸轉接屬新結構，完整支架與護罩須佈置後才能判定適配性。彈簧儲能可在回彈時釋放，跳躍仍需獨立阻尼與止擋。工作行程與線性剛度用於概念選型，彈簧固高、疲勞、屈曲與導桿實物未驗證。

同輪力靜力條件下，小腿自由體上的力及作用點都維持原樣，因此連桿軸力與膝樞軸反力變化各為 0，馬達端所需淨扭力減少。壓縮彈簧的反力則新增於髖端曲柄、外支承和大腿固定座。跳躍的輪力及姿勢會受助力改變，現有 2.1 kN 只作比較基準。GE10C 的專案 C₀ 為 21.6 kN，3.0 kN 預警，3.4 kN 過載停機。2.1 kN 相對停機線餘 1.3 kN，軸承本體 s₀ 約 10.3，膝轂與連桿端接頭仍要獨立核算。 [SKF 目錄 GE 10 C](https://www.boie.de/ftp/pub/skf/4407I_G.pdf#page=76)

## 下一步要確認的事

1. 先確認 03 的同軸聯接、髖端支承外移、馬達與護罩空間，以及 500 N 下膝轂的新跨距和額定負荷。
2. 用完整三維掃掠核對所有支架、止推、線束與緊固件。用供應商圖面補眼座公差、阻尼曲線、彈簧固高及疲勞。
3. 對 02 取得廠商可接受的壓縮速度–力–循環包絡，再決定限速、另置阻尼或站立區解耦。對 03 的高速工況另做閉迴路落地模擬，讀輪力、連桿力與兩顆軸承反力。

## 圖件

- 01 自行車後避震 [整機](render/01_stand700.png) · [膝部](render/01_knee.png)
- 02 跨膝氮氣彈簧 [整機](render/02_stand700.png) · [膝部](render/02_knee.png)
- 03 髖端曲柄壓縮彈簧 [整機](render/03_stand700.png) · [膝部及曲柄](render/03_knee.png)
- [三方案並排](render/07_comparison.png)

## 重跑

從本目錄執行。各案可用 `study.py bike`、`study.py gas`、`study.py crank` 個別重跑，以 `all` 產生共享資料。01 讀取前案資料並補 800 mm 報表點，沿用原方案與落地結果。另以前案 `air_shock_v3.py` 的 3D 小腿自由體補算靜力 / 快速壓縮矩陣，先逐列重現前案存檔再補缺列，再從 `landing_v3.json` 整理逐跳落地矩陣與最壞值對應的跳高，寫進 `results.json` 的 `bike.static`、`bike.landing`。計算與渲染均離線。Blender 需既有 `sim/blender/cache/robot_meshes.npz` 與 `扭簧裝配/poses.json`。PDF 沿用 Markdown → Chromium 列印流程，由 Playwright 驅動本機 Chrome 或內建 Chromium。

```powershell
& ~/anaconda3/python.exe -B study.py all
& 'C:/Program Files/Blender Foundation/Blender 4.4/blender.exe' -b --factory-startup --python-exit-code 1 -P render_options.py -- "$env:TEMP/knee-renders"
& ~/anaconda3/python.exe -B annotate.py "$env:TEMP/knee-renders"
& ~/anaconda3/python.exe -B build_pdf.py
```

計算輸出與假設 · 數值資料






