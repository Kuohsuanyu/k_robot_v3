# 雙足輪式 v1 訊號板 (signal_board_v1)

4 路 CAN → 一條 USB-C 到 Jetson，並把降壓後的 12V 分成 4 路 12V、4 路 5V、1 路 3.3V。
日期 2026-12-24，狀態：**設計稿，尚未打樣、尚未上電驗證**。初學者講解見 `電路教學.md`。

## 規格

| 項目 | 規格 |
|---|---|
| 輸入 | 12V (11–13.2V，可熱插拔)，綠色螺絲端子座 9.5mm 2P (32A，1 = +，2 = −)，保險絲 15A，防反接。**不可接 48V** |
| 12V 輸出 | 螺絲端子座 5.08mm 2P ×4 (1 = +，2 = −)：Jetson 路持續 3.5A，其餘各 1.8A (典型限流值 3.96A / 2.04A，誤差 ±7.5%) |
| 5V 輸出 | 螺絲端子座 3.81mm 2P ×4，每路持續 1.8A (典型限流 2.04A)，**外接合計最多 5A** (降壓器 6A，要留給 3.3V 與餘裕) (1 腳 = +5V，2 腳 = GND) |
| 3.3V 輸出 | 螺絲端子座 3.81mm 3P ×1，約 0.3A (1 = 3.3V，2/3 = GND) |
| CAN | 4 路，螺絲端子座 3.81mm 3P (1 = CANH，2 = CANL，3 = GND)，CAN 2.0，硬體可到 CAN FD |
| 終端 | 每路 120Ω，跳線帽選用 |
| USB | USB-C，CAN 半邊由 USB 供電，與 12V 無關 |
| 板子 | 160 × 100 mm，4 層，4 × M3 孔 (距邊 4 mm) |

**端子座沒有防呆**：12V 用較大的 5.08mm、5V 用 3.81mm，板上印有電壓與 +/−，鎖線前務必核對。

通道分配：CAN1 左腿、CAN2 右腿、CAN3 BMS、CAN4 備用。

## 依據的開源專案

| 專案 | 用到什麼 |
|---|---|
| [linux-automation/candleLightFD](https://github.com/linux-automation/candleLightFD) | USB-CAN 電路，MCU 腳位完全相同 |
| [CANnectivity](https://github.com/CANnectivity/cannectivity) (Apache-2.0) | 韌體，板名 `candlelightfd/stm32g0b1xx/dual`，兩顆 MCU 燒同一份 |
| [pollen-robotics/power-supply-board](https://github.com/pollen-robotics/power-supply-board) | 參考「一路輸入分多路輸出」的概念 |
| [Roboparty/RP1_hardware](https://github.com/Roboparty/RP1_hardware)、[mjbots/power_dist](https://github.com/mjbots/power_dist) | 參考 CAN 依部位分段、供電保護的做法 |
| TI [TPS2595](https://www.ti.com/lit/ds/symlink/tps2595.pdf)、[TPS56637](https://www.ti.com/lit/ds/symlink/tps56637.pdf) 規格書 | 電源電路與計算公式 (5V 照 TI 6A 參考設計) |

通訊部分沿用 `學習資料/kicad/projects/usb2can_4ch_pdb` (2026-12-11)，`tools/cmp_old.py` 可逐腳位比對。

## 使用前必看

1. **JetPack 6 沒有內建 `gs_usb` 驅動**，要自己編核心模組，否則 Jetson 看不到 can0–can3。先在 Jetson 上跑 `zcat /proc/config.gz | grep CONFIG_CAN_GS_USB` 確認。
2. **12V 降壓模組要夠力**：四路 12V 加 5V 全滿約 11.4A。先估實際用電再選模組。
3. **12V 輸入可以熱插拔**：U300 (TPS259824O) 約 26 ms 緩啟動，充電電流約 0.44A；約 16.9V 過壓切斷；總限流約 14.7A，重試約 4 次後鎖定，重新插電才恢復。Q1 + U301 (LM74700) 防反接也防倒流，拔下的插頭不帶電。**已知限制 (第五輪審查)**：通電時若把輸入線直接短路，U301 關斷前不到 1 µs 內，U300 可能短暫承受超過規格的反向電壓；D303 (SS34) 在 −20°C 的低電流壓降原廠沒有保證。兩者都要在樣板上實測，測試前不要故意短路輸入。但螺絲端子座不要帶電鎖線，請在線上加防呆插頭或開關。量 R305 兩端電壓可知總電流 (0.125V = 1A)。
4. Jetson 載板的輸入範圍要先確認能吃 12V。
5. CAN 接頭的 GND 只當訊號參考。馬達的 48V 負極一定要另外接粗線，不可讓馬達電流走這條細線。
6. BOOT 按鍵受 STM32 option byte `nBOOT_SEL` 影響：空白晶片會自動進 DFU；燒過之後若按鍵無效，用 SWD 排針重燒。
7. CH334R 早期批次可能沒有 MTT，到貨後用 USBTreeView 或 `lsusb -v` 確認。

## 向 JLC 下單 (含組裝)

檔案在 `jlc/`，所有零件都有 LCSC 料號，2026-12-24 查皆有庫存 (最少的是 STM32G0B1CCT6，119 顆；缺貨可改 C2847904，腳位相同)。

| 方案 (打板 5 片、組裝 2 片) | 料單 | 估價 (美金) | 加 UPS 運費約 $25.7 |
|---|---|---:|---:|
| 省錢：端子座、保險絲座、120R 排針自己焊 | `BOM_省錢.csv` + `CPL_省錢.csv` | 約 $198 | 約 $224 |
| 完整：全部由 JLC 焊 | `BOM.csv` + `CPL.csv` | 約 $227 | 約 $253 |

估價依據：裸板 $40.30 是 JLC 網頁實際報價；組裝費照 JLC 公開價目 (Economic)；零件用單價估，未含稅。實際以上傳後的報價為準。SWD 排針兩種方案都不裝。

**2026-12-24：先用完整方案 (全部 JLC 焊) 上傳看報價，再決定。** 若改採省錢方案，自己焊的零件 (每片數量；LCSC 料號供比對尺寸)：

| 位置 | 零件 | 每片 | LCSC |
|---|---|---:|---|
| J2 | KF950 螺絲端子 9.5mm 2P | 1 | C475106 |
| J400–J430 | KF128 螺絲端子 5.08mm 2P | 4 | C474952 |
| J500–J530 | KF128L 螺絲端子 3.81mm 2P | 4 | C474932 |
| J600、J10–J13 | KF128L 螺絲端子 3.81mm 3P | 5 | C474933 |
| F2 | ATO 保險絲座 XF-507P | 1 | C668119 |
| JP200–JP203 | 2.54mm 排針 1×2 | 4 | C492401 |

1. 上傳 `gerber.zip`：4 層、1.6 mm、外層銅厚 1 oz (2 oz 要多 $38.40)。1 oz 下先以總電流 8A 以內使用，量過溫升再往上加。
2. 開啟 PCB Assembly，選 Economic、Top Side、數量 2，上傳 `BOM.csv` 與 `CPL.csv` (省錢方案用 `_省錢` 那兩份)。
3. **一定要看零件預覽**：二極體、LED、電解電容、晶片的方向。座標檔已依官方封裝逐顆補正，但尚未經 JLC 實際預覽。
4. 端子座、保險絲座、排針是插件，要選可做插件組裝的服務，或自己焊。
5. 另外自備：15A ATO 保險絲片、2.54mm 跳線帽 (如 C100114)。

## 重新產生

```bash
bash check.sh        # 電路圖 + ERC + PDF
```
PCB：`tools/pcb_place.py` → `tools/dsn.py export` → Freerouting → `tools/dsn.py import` → `tools/pcb_finish.py` (即 `route.sh` → `route_finish.sh`)。下單檔：`bash jlc.sh`。
在 KiCad 裡手動改過之後，就不要再跑產生腳本，會被覆蓋。
