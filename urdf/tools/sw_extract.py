"""從執行中的 SolidWorks 讀出組合件所有元件的位姿與零件質量性質 → sw_extract.json
用法: (base conda, 需 pywin32) python sw_extract.py
"""
import json, sys, os
import win32com.client as w

sw = w.GetActiveObject("SldWorks.Application")
asm = None
d = sw.GetFirstDocument
while d is not None:
    if d.GetType == 2 and d.GetTitle.startswith("biped_wheel_v1"):
        asm = d
        break
    d = d.GetNext
if asm is None:
    sys.exit("biped_wheel_v1 assembly not open")

out = {"components": [], "parts": {}}
comps = asm.GetComponents(False)
for c in comps:
    if c.IsSuppressed:
        continue
    path = c.GetPathName
    t = list(c.Transform2.ArrayData)
    out["components"].append({"name": c.Name2, "path": path, "T": t})
    if path in out["parts"]:
        continue
    md = c.GetModelDoc2
    mp = md.Extension.CreateMassProperty
    try:
        mp.UseSystemUnits = True
    except Exception:
        pass
    com = list(mp.CenterOfMass)
    I = list(mp.GetMomentOfInertia(0))
    box = list(md.GetPartBox(True)) if md.GetType == 1 else None
    out["parts"][path] = {"mass": mp.Mass, "com": com, "I": I, "box": box,
                          "material": md.MaterialIdName if md.GetType == 1 else ""}
dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sw_extract.json")
json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("components", len(out["components"]), "parts", len(out["parts"]))
