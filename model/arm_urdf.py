# 由 k1_v7.urdf＋k1_v7_arm.xml 產生手臂版 URDF（手臂收合、固定在機身，當負重用）。（MuJoCo 環境） 執行
import os, re
H = os.path.dirname(os.path.abspath(__file__)); u = open(os.path.join(H, "k1_v7.urdf"), encoding="utf-8").read(); x = open(os.path.join(H, "k1_v7_arm.xml"), encoding="utf-8").read()
b = x[x.index('<body name="base_link"'):x.index('<body name="thigh_L"')]; p, m, I = re.search(r'<inertial pos="([^"]+)" mass="([^"]+)" fullinertia="([^"]+)"', b).groups(); I = I.split()
new = '<inertial><origin xyz="%s"/><mass value="%s"/><inertia ixx="%s" iyy="%s" izz="%s" ixy="%s" ixz="%s" iyz="%s"/></inertial>' % (p, m, *I)
i = u.index('<link name="base_link">'); j = u.index("</link>", i); L = re.sub(r"<inertial>.*?</inertial>", new, u[i:j], count=1, flags=re.S)
L += "".join('<visual><geometry><mesh filename="meshes/%s.stl"/></geometry><material name="%s"><color rgba="%s"/></material></visual>' % (n, n.split("_")[1], c) for n, c in re.findall(r'mesh="(arm_\w+)" rgba="([^"]+)"', b))
q, s = re.search(r'name="col_arm"[^>]*pos="([^"]+)" size="([^"]+)"', b).groups(); L += '<collision><origin xyz="%s"/><geometry><box size="%s"/></geometry></collision>' % (q, " ".join("%.6g" % (2 * float(v)) for v in s.split()))
open(os.path.join(H, "k1_v7_arm.urdf"), "w", encoding="utf-8").write((u[:i] + L + u[j:]).replace('<robot name="k1_v7">', '<robot name="k1_v7_arm">'))
