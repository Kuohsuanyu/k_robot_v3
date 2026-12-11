# 小工具

| 檔案 | 用途 |
|---|---|
| **`控制台.bat`** | 雙擊開啟訓練控制台（`dashboard.py`） |
| `dashboard.py` | 訓練進度面板 + 各種按鈕（見下） |
| `away_mode.py` | 「我不在電腦前」模式開關（命令列：`python tools/away_mode.py on / off`；`auto on / off` 設定開始訓練時是否自動開啟） |
| `settings.json` | 工具設定：`auto_away_on_train`（開始訓練時自動開「我不在電腦前」，預設 true）、`auto_min_steps`（低於這個步數的短測試不觸發，預設 100 萬） |
| `build_docs_pdf.py` | 把 `sim/rl/README.md` + `sim/rl/docs/01–05` 合成 PDF → `docs/report/雙足輪式v1_RL說明文件.pdf` |
| `showcase.py` | GitHub 首頁「最新進度」展示（每個跳躍階段 GIF + mp4 + 數據）；`--push` 推一次、`--watch` 有新影片 / 評估就自動更新推送 |
| `make_pack.py` | 交接包（FEA 載荷工況 + STEP、RL 訓練包、報告）→ `工作資料/biped_wheel_v1_pack_<日期>/` + zip |
| `logs/` | 工具啟動的背景工作 log（不上傳 git） |

## 控制台

![](../docs/figures/dashboard.png)

- **進度卡片**（每 20 秒更新）：每個訓練階段的模仿學習輪數、PPO 步數 / 目標、預計完成時間、跌倒率、速度追蹤、跳躍誤差、輪力、地形等級、腿電流，右邊是跌倒率（紅）/ 跳躍誤差（藍）曲線。雙擊階段名稱打開 `train.log`。
- **○ 我不在電腦前**：開啟後，Claude Code 在這個專案裡做常規工作（跑 Python 腳本、編輯 `sim/ docs/ tools/`、git add / commit / push）不必等你按確認。
  - 仍會詢問：刪資料夾、安裝套件、動到專案外的檔案等不在清單內的動作。
  - 一律禁止：`git push --force`、`git reset --hard`、`git clean`。
  - 規則寫在 `.claude/settings.local.json`（只在本機）。**第一次開啟後若沒生效**，在 Claude Code 輸入 `/hooks` 開一次再關掉（重新載入設定），或重開對話。
- **開始訓練時自動開「我不在電腦前」**（預設勾選，存在 `tools/settings.json`）：每次開始正式訓練就自動判斷並開啟，不用記得手動按。
  - 觸發：`train.py` 步數 ≥ 100 萬、`bc_pretrain.py` 輪數 ≥ 3、`pipeline.py --run`（不管是控制台、命令列還是 Claude 啟動的都算）；控制台開著時也會偵測「已經在跑」的訓練。
  - 不觸發：冒煙測試等短訓練、已經是開啟狀態、取消勾選。
  - 自動開啟後**不會自動關閉**（訓練完還要評估、錄影、推送）；按鈕會顯示「開啟中 (自動)」，回到電腦前按一下就關閉。手動關掉後，同一個訓練不會再把它打開。
- **訓練結束自動接下一階段**：勾選後，只要沒有訓練在跑，就自動執行 `pipeline.py --run` 從下一個沒完成的階段開始（不需要 Claude）。同一階段 6 小時內只自動啟動一次，避免失敗時無限重試。
- **接著訓練**：手動啟動同上。
- **完善架構**：另開一個 Claude Code（背景執行，不需要操作），依 `sim/rl/docs` 的待辦盡可能完善架構 → 小規模測試 → 更新文件 → 產生 PDF → commit（不 push）。不會停止正在跑的訓練。報告寫在 `tools/logs/improve_report_*.md`。會用到 Claude 用量；若同時也在對話裡改同一批檔案，兩邊可能互相覆蓋。
- **產生說明 PDF**：約 10 秒，完成後打開 `docs/report/`。

## 限制

- Claude 只有在「有工作進行中」時才會動：對話裡正在等背景訓練完成的話，訓練結束會自動叫醒 Claude 繼續；如果對話已經結束、沒有在等任何東西，「我不在電腦前」只是讓它不卡在確認，並不會自己開始新工作——那種情況用「完善架構」或「自動接下一階段」。
- 控制台關掉不影響正在跑的訓練。
