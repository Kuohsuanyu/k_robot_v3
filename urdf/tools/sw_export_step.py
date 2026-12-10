"""把組合件用到的每個零件存成 STEP (零件座標) 到暫存資料夾, 之後由 step2stl.py 轉 STL"""
import json, os, sys
import win32com.client as w
HERE = os.path.dirname(os.path.abspath(__file__))
TMP = sys.argv[1]
os.makedirs(TMP, exist_ok=True)
data = json.load(open(os.path.join(HERE, "sw_extract.json"), encoding="utf-8"))
sw = w.GetActiveObject("SldWorks.Application")
docs = {}
d = sw.GetFirstDocument
while d is not None:
    docs[d.GetPathName.lower()] = d
    d = d.GetNext
for path in data["parts"]:
    name = os.path.splitext(os.path.basename(path))[0]
    dst = os.path.join(TMP, name + ".step")
    md = docs.get(path.lower())
    if md is None:
        print("not loaded", name); continue
    md.SaveAs3(dst, 0, 2)
    print(name, os.path.exists(dst))
