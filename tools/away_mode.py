"""「我不在電腦前」模式: 開啟時讓 Claude Code 在這個專案裡做常規工作不必等你按確認。

    python tools/away_mode.py on      # 開啟
    python tools/away_mode.py off     # 關閉 (只移除這支程式加進去的規則, 你自己加的不動)
    python tools/away_mode.py         # 看狀態
    python tools/away_mode.py auto on|off   # 開始訓練時是否自動開啟

寫入 <專案>/.claude/settings.local.json 與 <專案>/sim/rl/.claude/settings.local.json
(Claude 工作階段可能從任一個資料夾開始, 兩邊都寫)。settings.local.json 只在本機, 不會上傳 git。

允許的範圍 (刻意保守):
  - 用專案的 Python 環境跑腳本 (訓練、評估、錄影、產生文件)
  - 讀檔、搜尋; 編輯專案內 sim/ docs/ tools/ README
  - git add / commit / status / log / diff, 以及 git push origin main (不含 --force)
  - 查看行程、檔案時間 (PowerShell Get-Process / Get-Item)
明確禁止 (就算開啟也一樣):
  - git push --force / -f、git reset --hard、git clean、rm -rf 專案外 / 家目錄
不在允許清單裡的動作 (例如安裝套件、刪資料夾、動到專案外的檔案) 仍然會跳出確認。

自動開啟 (tools/settings.json 的 "auto_away_on_train", 預設 true):
  每次開始正式訓練 (train.py 步數 >= "auto_min_steps"、bc_pretrain.py、pipeline.py --run) 會自動判斷:
  設定開著且目前是關閉 → 自動開啟; 短的冒煙測試不觸發。自動開啟後不會自動關閉
  (訓練完還要評估、錄影、推送), 回到電腦前在控制台按一下就關閉。

注意: Claude Code 只會自動讀「工作階段開始時就存在」的設定檔。第一次建立後若沒生效,
在 Claude Code 輸入 /hooks 開一次再關掉 (會重新載入設定), 或重新開啟對話。
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = "C:/Users/ag133/anaconda3/envs/mujoco_env/python.exe"
STATE = os.path.join(ROOT, "tools", ".away_state.json")
CFG = os.path.join(ROOT, "tools", "settings.json")
CFG_DEFAULT = {"auto_away_on_train": True, "auto_min_steps": 1e6}

_COMMON_ALLOW = [
    f"Bash({PY} *)",
    f"Bash(PYTHONIOENCODING=utf-8 {PY} *)",
    "Bash(cd *)",
    "Bash(python -c *)",
    "Bash(git add *)", "Bash(git commit *)", "Bash(git status*)", "Bash(git log *)", "Bash(git diff *)",
    "Bash(git push origin main)", "Bash(git push)",
    "Bash(ls *)", "Bash(cat *)", "Bash(head *)", "Bash(tail *)", "Bash(grep *)", "Bash(sed -n *)", "Bash(wc *)",
    "Bash(date)", "Bash(mkdir -p *)",
    "PowerShell(Get-Process *)", "PowerShell(Get-Item *)", "PowerShell(Get-ChildItem *)",
    "Read", "Glob", "Grep",
]
_DENY = [
    "Bash(git push --force*)", "Bash(git push -f*)", "Bash(git push * --force*)", "Bash(git push * -f*)",
    "Bash(git reset --hard*)", "Bash(git clean*)", "Bash(rm -rf /*)", "Bash(rm -rf ~*)",
]
# 編輯路徑規則用 "~/" (家目錄) 開頭的絕對路徑, 兩個設定檔都通用
_P = "~/Desktop/工作資料/雙足輪式_v1"
_EDIT = [f"Edit({_P}/sim/**)", f"Edit({_P}/docs/**)", f"Edit({_P}/tools/**)", f"Edit({_P}/README.md)"]
TARGETS = {
    os.path.join(ROOT, ".claude", "settings.local.json"): _COMMON_ALLOW + _EDIT,
    os.path.join(ROOT, "sim", "rl", ".claude", "settings.local.json"): _COMMON_ALLOW + _EDIT,
}


def _load(p):
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            txt = f.read().strip()
        return json.loads(txt) if txt else {}
    return {}


def _save(p, d):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    os.replace(tmp, p)


def load_cfg():
    d = dict(CFG_DEFAULT)
    try:
        d.update(_load(CFG))
    except Exception:
        pass
    return d


def set_cfg(**kw):
    d = load_cfg()
    d.update(kw)
    _save(CFG, d)
    return d


def is_on():
    return os.path.exists(STATE)


def turn_on(auto=None):
    if is_on():
        return "已經是開啟狀態"
    added = {}
    for p, allow in TARGETS.items():
        d = _load(p)
        perm = d.setdefault("permissions", {})
        a, dn = perm.setdefault("allow", []), perm.setdefault("deny", [])
        new_a = [r for r in allow if r not in a]
        new_d = [r for r in _DENY if r not in dn]
        a += new_a
        dn += new_d
        _save(p, d)
        added[p] = dict(allow=new_a, deny=new_d)
    n = len(added)
    if auto:
        added["_auto"] = dict(reason=auto, time=time.strftime("%Y-%m-%d %H:%M"))
    _save(STATE, added)
    return f"已{'自動' if auto else ''}開啟: 寫入 {n} 個設定檔" + (f" (因為 {auto})" if auto else "")


def auto_info():
    """自動開啟的原因 (手動開啟或關閉時為 None)"""
    return _load(STATE).get("_auto") if is_on() else None


def auto_on_train(reason, steps=None):
    """訓練開始時呼叫。自動判斷: 設定開著、不是短測試、目前關閉 → 開啟。回傳訊息或 None (不動作)"""
    cfg = load_cfg()
    if not cfg["auto_away_on_train"] or is_on():
        return None
    if steps is not None and steps < float(cfg["auto_min_steps"]):
        return None
    return turn_on(auto=reason)


def turn_off():
    if not is_on():
        return "已經是關閉狀態"
    added = _load(STATE)
    for p, rules in added.items():
        if p.startswith("_"):
            continue
        d = _load(p)
        perm = d.get("permissions", {})
        for k in ("allow", "deny"):
            if k in perm:
                perm[k] = [r for r in perm[k] if r not in rules[k]]
                if not perm[k]:
                    del perm[k]
        if "permissions" in d and not d["permissions"]:
            del d["permissions"]
        _save(p, d)
    os.remove(STATE)
    return "已關閉: 只移除這支程式加的規則"


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "on":
        print(turn_on())
    elif cmd == "off":
        print(turn_off())
    elif cmd == "auto":                     # python tools/away_mode.py auto on|off
        v = (sys.argv[2] if len(sys.argv) > 2 else "on") == "on"
        set_cfg(auto_away_on_train=v)
        print("開始訓練時自動開啟:", "是" if v else "否")
    else:
        a = auto_info()
        print("我不在電腦前模式:", ("開啟" + (f" (自動, {a['time']} {a['reason']})" if a else "")) if is_on() else "關閉")
        print("開始訓練時自動開啟:", "是" if load_cfg()["auto_away_on_train"] else "否")
