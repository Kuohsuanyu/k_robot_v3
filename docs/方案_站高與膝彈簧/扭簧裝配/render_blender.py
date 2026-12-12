"""Blender 4.4 渲染: 膝同軸扭簧裝配概念 (方案 B1)。機器人網格 / 姿勢 = MuJoCo 模型 (與模擬一致), 新零件依 spring_asm.py 參數建。

    python -B spring_asm.py > asm_out.md                                     # 參數 / 檢核
    mujoco_env/python.exe -B pose_dump.py                                    # 姿勢 → poses.json
    "C:/Program Files/Blender Foundation/Blender 4.4/blender.exe" -b --factory-startup -P render_blender.py -- [--preview] [--only a,b]
    python -B annotate.py                                                    # 加標號 / 中文說明 → img/

輸出: render/*.png (原圖) + render/labels.json (標號點的像素座標, 給 annotate.py)
"""
import json
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import spring_asm as S  # noqa: E402

PROJ = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
NPZ = os.path.join(PROJ, "sim", "blender", "cache", "robot_meshes.npz")
OUT = os.path.join(HERE, "render")
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
PREVIEW = "--preview" in argv
ONLY = set(argv[argv.index("--only") + 1].split(",")) if "--only" in argv else None
POSES = json.load(open(os.path.join(HERE, "poses.json"), encoding="utf-8"))
LABELS = {}


# ------------------------------------------------------------------ 材質
def srgb(h):
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(((x + 0.055) / 1.055) ** 2.4 if x > 0.04045 else x / 12.92 for x in c)


MATS = {}


def principled(name, hexc, metallic=0.0, rough=0.5, alpha=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*srgb(hexc), 1.0)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    if alpha < 1:
        b.inputs["Alpha"].default_value = alpha
    MATS[name] = m
    return m


def build_materials():
    principled("leg", "#4a4f57", 0.8, 0.35)
    principled("motor", "#1c1d20", 0.6, 0.42)
    principled("alu", "#c9cdd2", 1.0, 0.3)
    principled("steel", "#b8bcc2", 1.0, 0.2)
    principled("rubber", "#121212", 0.0, 0.8)
    principled("body", "#9aa0a7", 0.9, 0.4)
    principled("ghost", "#9aa0a7", 0.0, 0.5, alpha=0.18)
    # 新零件: 顏色 = 跟著誰動
    principled("spring", "#e8731c", 0.55, 0.3)       # 扭簧 (橘)
    principled("thigh_side", "#2f6fd6", 0.6, 0.32)   # 跟大腿一起動 (藍): 錨定環 / 膝軸加長 / 端蓋
    principled("shank_side", "#23a06b", 0.6, 0.32)   # 跟小腿一起動 (綠): 座板 / 支柱 / 外蓋
    principled("pu", "#f2c200", 0.0, 0.55)           # PU 緩衝套 (黃)
    principled("pom", "#f1f1ee", 0.0, 0.4)           # POM 心軸套 (白)
    principled("bronze", "#b07a3a", 1.0, 0.3)
    principled("cap_glass", "#23a06b", 0.3, 0.3, alpha=0.28)


def mat_for(mesh):
    p = mesh
    if p.startswith(("RS04_MAIN", "RS03_MAIN", "RS04_HORN", "RS03_HORN")):
        return "motor"
    if p.startswith(("thigh", "shank", "crank", "coupler")):
        return "leg"
    if p.startswith("wheel_tire"):
        return "rubber"
    if p.startswith(("bearing", "pin_", "knee_shaft", "shim", "wheel_spokes", "disc_rotor")):
        return "steel"
    if p.startswith(("wheel_rim", "wheel_disc", "hub_disc", "knee_yoke", "rs03_mount", "knee_sleeve", "tube_al")):
        return "alu"
    if "pacf" in p:
        return "motor"
    return "body"


# ------------------------------------------------------------------ 機器人網格
NPZD = None
MESH_DATA = {}


def robot_mesh(name):
    if name in MESH_DATA:
        return MESH_DATA[name]
    v, f = NPZD[name + "__v"], NPZD[name + "__f"]
    me = bpy.data.meshes.new(name)
    me.from_pydata(v.tolist(), [], f.tolist())
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = False
    MESH_DATA[name] = me
    return me


def mat_from(pos, mat9):
    M = Matrix([mat9[0:3], mat9[3:6], mat9[6:9]]).to_4x4()
    M.translation = Vector(pos)
    return M


def add_robot(pose, coll, bodies=None, ghost_other=False):
    for g in pose["geoms"]:
        if bodies and g["body"] not in bodies:
            if not ghost_other:
                continue
            key = "ghost"
        else:
            key = mat_for(g["mesh"])
        ob = bpy.data.objects.new(g["mesh"], robot_mesh(g["mesh"]))
        ob.matrix_world = mat_from(g["pos"], g["mat"])
        ob.data.materials.clear()
        ob.data.materials.append(MATS[key])
        coll.objects.link(ob)


def frames(pose):
    """膝座標系 (小腿 body = 原點在膝軸, y 往外); 大腿側零件用 thigh @ T(knee)。單位 m。"""
    fr = pose["frames"]
    Mt = mat_from(fr["thigh_L"]["pos"], fr["thigh_L"]["mat"]) @ Matrix.Translation((0, 0.0305, -0.32))
    Ms = mat_from(fr["shank_L"]["pos"], fr["shank_L"]["mat"])
    flex = -math.degrees(pose["q"]["knee_L"])
    return Mt, Ms, flex


# ------------------------------------------------------------------ 新零件 (膝座標, mm → m)
def ly(y_rel):
    return (y_rel - S.Y_SHANK_BODY) / 1000.0


def pt(r, th):
    t = math.radians(th)
    return (r * math.sin(t) / 1000.0, -r * math.cos(t) / 1000.0)      # (x, z)


def hull(points):
    pts = sorted(set(points))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]


def circle_pts(cx, cz, r, n=64):
    return [(cx + r * math.cos(2 * math.pi * k / n), cz + r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def prism(name, poly_xz, y0, y1, holes=(), mat="alu", M=None, coll=None, smooth=False):
    """2D 輪廓 (x,z, m) 沿 y (y_rel mm) 擠出; holes = [(cx, cz, r)] 用布林挖孔。"""
    bm = bmesh.new()
    vb = [bm.verts.new((x, ly(y0), z)) for x, z in poly_xz]
    f = bm.faces.new(vb)
    bmesh.ops.recalc_face_normals(bm, faces=[f])
    ext = bmesh.ops.extrude_face_region(bm, geom=[f])
    vs = [e for e in ext["geom"] if isinstance(e, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=vs, vec=(0, ly(y1) - ly(y0), 0))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    for i, (cx, cz, r) in enumerate(holes):
        cut = cyl(f"{name}_cut{i}", r, 0, y0 - 1, y1 + 1, center=(cx, cz), coll=coll, raw=True)
        mod = ob.modifiers.new("hole", "BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.object = cut
        mod.solver = "EXACT"
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.data.objects.remove(cut)
    ob.data.materials.append(MATS[mat])
    if M is not None:
        ob.matrix_world = M
    return ob


def cyl(name, r_out, r_in, y0, y1, center=(0.0, 0.0), mat="alu", M=None, coll=None, raw=False, seg=64):
    """沿 y 的圓柱 / 圓管 (半徑 mm, 中心 (x,z) m)。"""
    bm = bmesh.new()
    cx, cz = center
    for r, y in ((r_out, None),):
        pass
    outer0 = [bm.verts.new((cx + r_out / 1000 * math.cos(a), ly(y0), cz + r_out / 1000 * math.sin(a)))
              for a in np.linspace(0, 2 * math.pi, seg, endpoint=False)]
    outer1 = [bm.verts.new((v.co.x, ly(y1), v.co.z)) for v in outer0]
    for i in range(seg):
        j = (i + 1) % seg
        bm.faces.new((outer0[i], outer0[j], outer1[j], outer1[i]))
    if r_in > 0:
        inner0 = [bm.verts.new((cx + r_in / 1000 * math.cos(a), ly(y0), cz + r_in / 1000 * math.sin(a)))
                  for a in np.linspace(0, 2 * math.pi, seg, endpoint=False)]
        inner1 = [bm.verts.new((v.co.x, ly(y1), v.co.z)) for v in inner0]
        for i in range(seg):
            j = (i + 1) % seg
            bm.faces.new((inner0[j], inner0[i], inner1[i], inner1[j]))
            bm.faces.new((outer0[j], outer0[i], inner0[i], inner0[j]))
            bm.faces.new((outer1[i], outer1[j], inner1[j], inner1[i]))
    else:
        bm.faces.new(outer0[::-1])
        bm.faces.new(outer1)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    if not raw:
        ob.data.materials.append(MATS[mat])
        if M is not None:
            ob.matrix_world = M
    return ob


def spring_obj(flex, M, coll, dy=0.0):
    """扭簧 (小腿座標): 內腳 θ_in 插座板, 螺旋沿 +y 角度遞減, 外腳在 θ_out_thigh − flex 插錨定環。"""
    n, dm = S.coil_turns(flex)
    R = dm / 2
    st = S.stack()
    A = n * 360.0
    y_c0 = S.COIL_Y0 + S.WIRE_D / 2 + dy
    pts = []
    # 內腳: 座板孔底 → 第一圈
    for y in np.linspace(S.SEAT_Y[0] + 1.5 + dy, y_c0, 6):
        pts.append((*pt(S.LEG_R, S.THETA_IN), ly(y)))
    N = int(n * 72)
    for i in range(1, N + 1):
        u = i / N
        th = S.THETA_IN - u * A
        r = S.LEG_R + (R - S.LEG_R) * min(1, 8 * u, 8 * (1 - u))
        y = y_c0 + u * n * S.PITCH
        pts.append((*pt(r, th), ly(y)))
    th_end = S.THETA_IN - A
    y_end = y_c0 + n * S.PITCH
    for y in np.linspace(y_end, st["collar"][0] + 6 + dy, 6)[1:]:
        pts.append((*pt(S.LEG_R, th_end), ly(y)))
    cu = bpy.data.curves.new("spring", "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = S.WIRE_D / 2000
    cu.bevel_resolution = 4
    cu.use_fill_caps = True
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    for p, (x, z, y) in zip(sp.points, pts):
        p.co = (x, y, z, 1)
    ob = bpy.data.objects.new("spring", cu)
    ob.data.materials.append(MATS["spring"])
    ob.matrix_world = M
    coll.objects.link(ob)
    return ob, th_end


def ring(M, r, y_rel, c=(0.0, 0.0)):
    """圓周上一圈候選點 (世界座標); render() 會挑最靠近鏡頭的那個 = 看得到的那一面。"""
    return [M @ Vector((c[0] + r / 1000 * math.cos(a), ly(y_rel), c[1] + r / 1000 * math.sin(a)))
            for a in np.linspace(0, 2 * math.pi, 36, endpoint=False)]


def build_assembly(pose, coll, explode=None, hide=(), cap_mat="shank_side"):
    """explode = {key: 外推 mm}; 回傳 {標號: 世界座標點} 給標註用。"""
    Mt, Ms, flex = frames(pose)
    ex = explode or {}
    st = S.stack()
    lug_t, a_ext, a_deep, _ = S.stop_geometry()

    def T(key, M):
        return M @ Matrix.Translation((0, ex.get(key, 0) / 1000, 0))
    anchors = {}
    # ② 膝軸加長段 (大腿)
    if "shaft" not in hide:
        cyl("shaft_ext", S.SHAFT_D / 2, 0, st["shaft_ext"][0], st["shaft_ext"][1] + ex.get("shaft", 0),
            mat="thigh_side", M=Mt, coll=coll)
        anchors["2"] = Mt @ Vector((0.0, ly(st["shaft_ext"][1] + ex.get("shaft", 0) - 4), 0.0))
    # ① 彈簧座板 (小腿)
    seat_poly = hull(circle_pts(0, 0, 0.036) + circle_pts(*pt(S.STANDOFF_R, a_ext), 0.013)
                     + circle_pts(*pt(S.STANDOFF_R, a_deep), 0.013))
    M = T("seat", Ms)
    prism("seat", seat_poly, *S.SEAT_Y, holes=[(0, 0, S.SEAT_HOLE_D / 2)], mat="shank_side", M=M, coll=coll)
    anchors["1"] = M @ Vector((*pt(33, 180)[:1], ly(S.SEAT_Y[1]), pt(33, 180)[1]))
    # ⑨ POM 心軸套 (大腿, 跟軸)
    M = T("arbor", Mt)
    cyl("arbor", S.ARBOR_D / 2, S.SHAFT_D / 2 + 0.25, *st["arbor"], mat="pom", M=M, coll=coll)
    anchors["9"] = ring(M, S.ARBOR_D / 2, st["arbor"][0] + 6 if explode else st["arbor"][1] - 8)
    # ③ 扭簧 (小腿座標畫, 外腳跟著大腿)
    M = T("spring", Ms)
    sob, th_end = spring_obj(flex, M, coll)
    anchors["3"] = ring(M, S.COIL_DM / 2 + 3, st["coil"][0] + 45)
    # 自我檢查: 外腳端點 (小腿算) vs 錨定環孔 (大腿算)
    tip_s = Ms @ Vector((*pt(S.LEG_R, th_end)[:1], ly(st["collar"][0] + 6), pt(S.LEG_R, th_end)[1]))
    hole_t = Mt @ Vector((*pt(S.LEG_R, S.theta_out_thigh())[:1], ly(st["collar"][0] + 6), pt(S.LEG_R, S.theta_out_thigh())[1]))
    print(f"  [check] flex {flex:.1f}°: 外腳端 vs 錨定環孔 誤差 {(tip_s - hole_t).length*1000:.3f} mm")
    # ④ 錨定環 + 凸耳 (大腿)
    lug_c = pt(S.LUG["r1"] - S.LUG["w"] / 2, lug_t)
    collar_poly = hull(circle_pts(0, 0, S.COLLAR_R / 1000) + circle_pts(*lug_c, S.LUG["w"] / 2000))
    M = T("collar", Mt)
    prism("collar", collar_poly, *st["collar"], holes=[(0, 0, S.SHAFT_D / 2)], mat="thigh_side", M=M, coll=coll)
    anchors["4"] = M @ Vector((lug_c[0], ly(st["collar"][1]), lug_c[1]))
    # ⑤ 支柱 ×2 + ⑥ PU 套 (小腿)
    for tag, a in (("A", a_ext), ("B", a_deep)):
        M = T("standoff", Ms)
        c = pt(S.STANDOFF_R, a)
        cyl(f"standoff_{tag}", S.STANDOFF_D / 2, 0, *st["standoff"], center=c, mat="shank_side", M=M, coll=coll)
        M2 = T("pu", Ms)
        cyl(f"pu_{tag}", S.PU_OD / 2, S.STANDOFF_D / 2, *st["pu"], center=c, mat="pu", M=M2, coll=coll)
        anchors["5" + tag] = ring(M, S.STANDOFF_D / 2, st["standoff"][0] + 55, c)
        anchors["6" + tag] = ring(M2, S.PU_OD / 2, (st["pu"][0] + st["pu"][1]) / 2, c)
    if explode:                                       # 爆炸圖: 膝軸只露出座板外那一小段
        anchors["2"] = ring(Mt, S.SHAFT_D / 2, S.Y_BOSS_OUT + 2)
    # ⑦ 外蓋板 + 銅套 (小腿)
    if "cap" not in hide:
        cap_poly = hull(circle_pts(0, 0, 0.015) + circle_pts(*pt(S.STANDOFF_R, a_ext), 0.010)
                        + circle_pts(*pt(S.STANDOFF_R, a_deep), 0.010))
        M = T("cap", Ms)
        prism("cap", cap_poly, *st["cap"], holes=[(0, 0, 13.0)], mat=cap_mat, M=M, coll=coll)
        cyl("bush", 13.0, S.SHAFT_D / 2, *st["cap"], mat="bronze", M=M, coll=coll)
        anchors["7"] = M @ Vector((*pt(30, a_ext)[:1], ly(st["cap"][1]), pt(30, a_ext)[1]))
    # ⑧ 端蓋墊圈 + 螺絲 (大腿)
    if "end" not in hide:
        M = T("end", Mt)
        cyl("washer", S.END_WASHER[0] / 2, 4.5, *st["washer"], mat="thigh_side", M=M, coll=coll)
        cyl("screw", 6.5, 0, *st["screw"], mat="steel", M=M, coll=coll)
        anchors["8"] = M @ Vector((0.0, ly(st["screw"][1]), 0.0))
    return anchors


# ------------------------------------------------------------------ 場景
def setup(res, samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    MATS.clear()
    MESH_DATA.clear()
    build_materials()
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 16 if PREVIEW else samples
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 6
    sc.cycles.transparent_max_bounces = 16
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 50 if PREVIEW else 100
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    w = bpy.data.worlds.new("world")
    sc.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (*srgb("#e9ecef"), 1.0)
    bg.inputs[1].default_value = 0.9
    return sc.collection


def add_lights(coll, target):
    tx, ty, tz = target
    for name, off, size, energy in (("key", (1.2, 1.6, 1.8), 1.5, 160), ("fill", (-1.4, 1.2, 0.6), 2.0, 60),
                                    ("rim", (-0.6, -1.5, 1.4), 1.5, 90), ("front", (1.6, 0.3, 0.3), 1.5, 50)):
        ld = bpy.data.lights.new(name, "AREA")
        ld.size = size
        ld.energy = energy
        ob = bpy.data.objects.new(name, ld)
        ob.location = (tx + off[0], ty + off[1], tz + off[2])
        d = Vector(target) - Vector(ob.location)
        ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        coll.objects.link(ob)


def add_camera(coll, loc, target, lens=50, ortho=None, up="Y"):
    cd = bpy.data.cameras.new("cam")
    if ortho:
        cd.type = "ORTHO"
        cd.ortho_scale = ortho
    else:
        cd.lens = lens
    cd.clip_start = 0.01
    ob = bpy.data.objects.new("cam", cd)
    fwd = (Vector(target) - Vector(loc)).normalized()      # 明確 look-at: 畫面上方 = 世界 +Z
    right = fwd.cross(Vector((0, 0, 1))).normalized()
    cup = right.cross(fwd)
    R = Matrix((right, cup, -fwd)).transposed()
    ob.matrix_world = Matrix.Translation(loc) @ R.to_4x4()
    coll.objects.link(ob)
    bpy.context.scene.camera = ob
    return ob


def floor(coll, z=0.0):
    bpy.ops.mesh.primitive_plane_add(size=20, location=(0, 0, z))
    ob = bpy.context.active_object
    ob.data.materials.append(principled("floor", "#d5d9dd", 0.0, 0.6))


def render(name, anchors):
    sc = bpy.context.scene
    path = os.path.join(OUT, name + ".png")
    bpy.context.view_layer.update()
    W, H = sc.render.resolution_x, sc.render.resolution_y
    lab = {}
    cam = sc.camera.matrix_world.translation
    for k, p in anchors.items():
        if isinstance(p, list):
            p = min(p, key=lambda v: (v - cam).length)
        c = world_to_camera_view(sc, sc.camera, p)
        lab[k] = [c.x * W, (1 - c.y) * H]
    LABELS[name] = dict(size=[W, H], pts=lab)
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print(f"  → {path}")


def knee_world(pose):
    Mt, _, _ = frames(pose)
    return Mt.translation.copy()


# ------------------------------------------------------------------ 鏡頭
def shot_overview():
    pose = POSES["stand700"]
    coll = setup((1600, 1200), 96)
    floor(coll)
    add_robot(pose, coll)
    anchors = build_assembly(pose, coll)
    k = knee_world(pose)
    add_lights(coll, (k.x, k.y, 0.6))
    add_camera(coll, (k.x + 1.55, k.y + 1.75, 1.05), (k.x - 0.05, k.y - 0.05, 0.52), lens=45)
    render("01_overview_stand700", {"knee": k})


def shot_closeup(name, cap_hidden=False):
    pose = POSES["stand700"]
    coll = setup((1600, 1200), 128)
    floor(coll)
    legs = {"thigh_L", "shank_L", "wheel_L"}
    add_robot(pose, coll, bodies=legs, ghost_other=False)
    anchors = build_assembly(pose, coll, hide=("cap", "end") if cap_hidden else ())
    k = knee_world(pose)
    add_lights(coll, tuple(k))
    add_camera(coll, (k.x + 0.30, k.y + 0.42, k.z + 0.20), (k.x, k.y + 0.09, k.z - 0.01), lens=60)
    render(name, anchors)


def shot_explode():
    pose = POSES["stand700"]
    coll = setup((1800, 1200), 128)
    floor(coll)
    add_robot(pose, coll, bodies={"thigh_L", "shank_L"}, ghost_other=False)
    ex = dict(seat=20, arbor=50, spring=85, collar=175, standoff=215, pu=240, cap=262, end=290, shaft=0)
    anchors = build_assembly(pose, coll, explode=ex)
    k = knee_world(pose)
    add_lights(coll, (k.x, k.y + 0.2, k.z))
    add_camera(coll, (k.x + 0.66, k.y + 0.70, k.z + 0.30), (k.x, k.y + 0.24, k.z - 0.02), lens=45)
    render("03_explode", anchors)


def shot_axial(pname):
    """沿膝軸從外側看 (拿掉外蓋 / 端蓋): 看凸耳 vs PU 限位、扭簧繞緊。"""
    pose = POSES[pname]
    coll = setup((1000, 1000), 96)
    add_robot(pose, coll, bodies={"thigh_L", "shank_L", "wheel_L"}, ghost_other=False)
    anchors = build_assembly(pose, coll, hide=("cap", "end"))
    k = knee_world(pose)
    add_lights(coll, tuple(k))
    add_camera(coll, (k.x, k.y + 1.0, k.z), (k.x, k.y, k.z), ortho=0.26, up="Z")
    flex = -math.degrees(pose["q"]["knee_L"])
    render(f"04_axial_{pname}", anchors)
    LABELS[f"04_axial_{pname}"]["flex"] = flex
    LABELS[f"04_axial_{pname}"]["h"] = pose["h"]


SHOTS = {
    "overview": shot_overview,
    "closeup": lambda: shot_closeup("02a_closeup"),
    "closeup_open": lambda: shot_closeup("02b_closeup_no_cap", cap_hidden=True),
    "explode": shot_explode,
    "axial_ext": lambda: shot_axial("extended"),
    "axial_700": lambda: shot_axial("stand700"),
    "axial_deep": lambda: shot_axial("deep"),
}


def main():
    global NPZD
    os.makedirs(OUT, exist_ok=True)
    NPZD = np.load(NPZ)
    lp = os.path.join(OUT, "labels.json")
    if os.path.exists(lp):
        LABELS.update(json.load(open(lp, encoding="utf-8")))
    for name, fn in SHOTS.items():
        if ONLY and name not in ONLY:
            continue
        print(f"[shot] {name}")
        fn()
        with open(lp, "w", encoding="utf-8") as f:
            json.dump(LABELS, f, ensure_ascii=False, indent=1)


main()
