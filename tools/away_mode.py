"""「我不在電腦前」模式: 開啟時讓 Claude Code 在這個專案裡做常規工作不必等你按確認。

    python tools/away_mode.py on      # 開啟
    python tools/away_mode.py off     # 關閉 (只移除這支程式加進去的規則, 你自己加的不動)
    python tools/away_mode.py         # 看狀態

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

注意: Claude Code 只會自動讀「工作階段開始時就存在」的設定檔。第一次建立後若沒生效,
在 Claude Code 輸入 /hooks 開一次再關掉 (會重新載入設定), 或重新開啟對話。
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = "C:/Users/ag133/anaconda3/envs/mujoco_env/python.exe"
STATE = os.path.join(ROOT, "tools", ".away_state.json")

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


def is_on():
    return os.path.exists(STATE)


def turn_on():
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
    _save(STATE, added)
    return f"已開啟: 寫入 {len(added)} 個設定檔"


def turn_off():
    if not is_on():
        return "已經是關閉狀態"
    added = _load(STATE)
    for p, rules in added.items():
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
    else:
        print("我不在電腦前模式:", "開啟" if is_on() else "關閉")
