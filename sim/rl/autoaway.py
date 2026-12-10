"""訓練開始時自動判斷要不要開「我不在電腦前」模式 (規則與設定見 tools/away_mode.py、tools/settings.json)。
任何錯誤都只印一行, 絕不影響訓練。"""
import os
import sys

_TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tools")


def on_train_start(reason, steps=None):
    try:
        if _TOOLS not in sys.path:
            sys.path.insert(0, _TOOLS)
        import away_mode
        msg = away_mode.auto_on_train(reason, steps)
        if msg:
            print("[我不在電腦前]", msg, flush=True)
    except Exception as e:                       # noqa: BLE001
        print("[我不在電腦前] 自動判斷略過:", e, flush=True)
