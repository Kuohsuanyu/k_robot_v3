"""MuJoCo 讀不了含中文的路徑 → 先用 Python 把 XML 與 STL 讀進記憶體再交給 MuJoCo。
    from load_model import load
    m = load()                 # 場景 (地板 + 機器人)
    m = load(visual=False)     # 不載網格, 訓練時用 (快很多)
"""
import os, re
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
MESH = os.path.normpath(os.path.join(HERE, "..", "..", "urdf", "meshes"))


def scene_xml(visual=True):
    robot = open(os.path.join(HERE, "biped_wheel_v1.xml"), encoding="utf-8").read()
    robot = re.sub(r'meshdir="[^"]*"', 'meshdir=""', robot)
    if not visual:
        robot = re.sub(r"\s*<mesh [^>]*/>", "", robot)
        robot = re.sub(r'\s*<geom class="visual"[^>]*/>', "", robot)
    scene = open(os.path.join(HERE, "scene.xml"), encoding="utf-8").read()
    body = re.search(r"<mujoco[^>]*>(.*)</mujoco>", robot, re.S).group(1)
    scene = scene.replace('<include file="biped_wheel_v1.xml"/>', body)
    return scene


def load(visual=True):
    xml = scene_xml(visual)
    assets = {}
    if visual:
        for fn in set(re.findall(r'file="([^"]+\.stl)"', xml)):
            assets[fn] = open(os.path.join(MESH, fn), "rb").read()
    return mujoco.MjModel.from_xml_string(xml, assets)
