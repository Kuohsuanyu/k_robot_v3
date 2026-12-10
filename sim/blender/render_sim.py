"""Blender 4.4 擬真渲染: 用 MuJoCo 模擬軌跡 (sim/mujoco/log/*.npz) 擺放機器人, Cycles CPU 出圖 → docs/figures/render/

用法:
    "C:/Program Files/Blender Foundation/Blender 4.4/blender.exe" -b --factory-startup -P render_sim.py -- [--preview] [--only name1,name2]

鏡頭清單在 SHOTS; 每個鏡頭可放多個時間點的機器人 (多重曝光: 前面幾個半透明 = 移動軌跡, 最後一個不透明)。

RL 鏡頭 (scene="rl"): 軌跡由 sim/rl/record.py 錄製 (地形裁切 / 台階 / 站架 / 跳躍事件都在 log 的 meta 裡)。
  - 時間可寫數字 (s) 或事件名稱: "apex0" = 第 0 次跳躍頂點, "t0_1" = 第 1 次跳躍下指令, "land2" = 第 2 次落地;
    也可寫 ("apex1", -0.15) = 事件時間 + 偏移
  - cam_rel=(前, 左, 上, 看點高, 焦距) 以 anchor 時刻的機器人位置 / 朝向為基準 (機器人轉向也不用重調鏡頭)
  - log 不存在的鏡頭自動略過 (先訓練、錄製, 再渲染)
錄製指令見 sim/rl/README.md「Blender 渲染」。
"""
import json
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.normpath(os.path.join(HERE, "..", ".."))
LOG = os.path.join(PROJ, "sim", "mujoco", "log")
DOCK_STL = os.path.join(PROJ, "urdf", "meshes", "dock")
OUT = os.path.join(PROJ, "docs", "figures", "render")

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
PREVIEW = "--preview" in argv
ONLY = None
if "--only" in argv:
    ONLY = set(argv[argv.index("--only") + 1].split(","))

# ------------------------------------------------------------------ 鏡頭
# robots: [(log, t, alpha)]; cam: (位置, 注視點, 焦距 mm)
SHOTS = [
    dict(name="hero_standing", scene="dock", robots=[("dock_run", 32.0, 1.0)],
         cam=((1.55, -1.75, 1.05), (0.0, 0.0, 0.52), 50), res=(1600, 1200)),
    dict(name="dock_approach_sequence", scene="dock",
         robots=[("dock_run", 1.6, 0.35), ("dock_run", 3.0, 0.45), ("dock_run", 4.4, 0.55),
                 ("dock_run", 13.6, 0.65), ("dock_run", 24.0, 1.0)],
         cam=((0.1, -3.9, 1.75), (-1.0, 0.0, 0.4), 30), res=(1800, 1000)),
    dict(name="docked_closeup", scene="dock", robots=[("dock_run", 24.0, 1.0)],
         cam=((1.45, -1.6, 0.62), (0.02, 0.0, 0.40), 35), res=(1600, 1200)),
    dict(name="standup_leave_sequence", scene="dock",
         robots=[("dock_run", 29.2, 0.4), ("dock_run", 35.5, 0.6), ("dock_run", 37.0, 1.0)],
         cam=((0.9, -3.5, 1.75), (0.68, 0.0, 0.38), 32), res=(1800, 1000)),
    dict(name="terrain_ramp_sequence", scene="terrain",
         robots=[("terrain_run", 3.0, 0.35), ("terrain_run", 4.4, 0.45), ("terrain_run", 5.6, 0.6),
                 ("terrain_run", 6.9, 1.0)],
         cam=((1.4, -4.5, 1.75), (0.6, 0.0, 0.45), 30), res=(1800, 1000)),
    dict(name="terrain_obstacles_sequence", scene="terrain",
         robots=[("terrain_run", 8.85, 0.45), ("terrain_run", 10.5, 0.65), ("terrain_run", 11.45, 1.0)],
         cam=((4.75, -4.0, 1.45), (4.75, 0.0, 0.32), 32), res=(1800, 1000)),
    dict(name="exploded_robot", scene="studio", explode=True, robots=[("dock_run", 32.0, 1.0)],
         cam=((1.85, -2.05, 1.35), (0.0, 0.0, 0.66), 36), res=(1600, 1500)),
    dict(name="terrain_bump_closeup", scene="terrain", robots=[("terrain_run", 8.85, 1.0)],
         cam=((3.2, -1.5, 0.5), (3.8, 0.0, 0.32), 40), res=(1600, 1200)),
    # ---------------- RL (sim/rl/record.py 錄製) ----------------
    # 跳躍: 蹲 → 蹬 → 頂點 (收腿) → 落地, 側面多重曝光
    dict(name="rl_jump_sequence", scene="rl", anchor=("rl_jump", "apex2"),
         robots=[("rl_jump", ("t0_2", -0.30), 0.30), ("rl_jump", ("t0_2", 0.22), 0.45),
                 ("rl_jump", ("land2", 0.60), 0.55), ("rl_jump", "apex2", 1.0)],
         cam_rel=(0.4, -3.6, 0.6, 0.5, 38), res=(1800, 1100)),
    dict(name="rl_jump_apex_closeup", scene="rl", anchor=("rl_jump", "apex2"), robots=[("rl_jump", "apex2", 1.0)],
         cam_rel=(1.2, -1.9, 0.25, 0.5, 45), res=(1600, 1200)),
    # 上台階
    dict(name="rl_stairs_sequence", scene="rl", anchor=("rl_stairs", "apex1"),
         robots=[("rl_stairs", ("t0_0", 0.0), 0.3), ("rl_stairs", "apex0", 0.45), ("rl_stairs", ("land0", 0.4), 0.55),
                 ("rl_stairs", "apex1", 1.0)],
         cam_rel=(0.0, -3.6, 1.1, 0.5, 30), res=(1800, 1000)),
    # 碎石 / 斜坡 / 低摩擦: 跟拍
    dict(name="rl_gravel", scene="rl", anchor=("rl_gravel", 6.0),
         robots=[("rl_gravel", 3.0, 0.35), ("rl_gravel", 4.5, 0.55), ("rl_gravel", 6.0, 1.0)],
         cam_rel=(1.6, -2.4, 0.9, 0.35, 32), res=(1800, 1100)),
    dict(name="rl_slope", scene="rl", anchor=("rl_slope", 6.0),
         robots=[("rl_slope", 2.5, 0.35), ("rl_slope", 4.2, 0.55), ("rl_slope", 6.0, 1.0)],
         cam_rel=(0.5, -4.0, 1.2, 0.3, 30), res=(1800, 1000)),
    dict(name="rl_low_friction", scene="rl", anchor=("rl_friction", 5.0),
         robots=[("rl_friction", 3.0, 0.4), ("rl_friction", 5.0, 1.0)],
         cam_rel=(1.8, -2.6, 1.3, 0.3, 32), res=(1800, 1100)),
    # 從停靠站架起步
    dict(name="rl_dock_start", scene="rl", anchor=("rl_dock", 4.0),
         robots=[("rl_dock", 0.5, 0.35), ("rl_dock", 2.5, 0.55), ("rl_dock", 4.0, 1.0)],
         cam_rel=(0.6, -3.4, 1.3, 0.4, 30), res=(1800, 1000)),
]

# ------------------------------------------------------------------ 材質
def principled(name, base, metallic=0.0, rough=0.5, coat=0.0, aniso=0.0, emission=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*base, 1.0)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    if coat:
        b.inputs["Coat Weight"].default_value = coat
    if aniso:
        b.inputs["Anisotropic"].default_value = aniso
    return m


def noisy(name, c0, c1, rough, scale=10.0):
    """細微雜訊色差的漫射材質 (混凝土 / 橡膠墊)"""
    m = principled(name, srgb(c0), 0.0, rough)
    nt = m.node_tree
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = scale
    nz.inputs["Detail"].default_value = 10.0
    cr = nt.nodes.new("ShaderNodeValToRGB")
    cr.color_ramp.elements[0].color = (*srgb(c0), 1)
    cr.color_ramp.elements[1].color = (*srgb(c1), 1)
    nt.links.new(nz.outputs["Fac"], cr.inputs["Fac"])
    nt.links.new(cr.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    return m


def gravel_mat():
    """碎石: Voronoi 分格 → 每顆石頭不同灰褐色 + 邊緣暗 (幾何起伏來自高度場)"""
    m = principled("gravel", srgb("#7d7468"), 0.0, 0.9)
    nt = m.node_tree
    tc = nt.nodes.new("ShaderNodeTexCoord")
    vo = nt.nodes.new("ShaderNodeTexVoronoi")
    vo.inputs["Scale"].default_value = 22.0
    nt.links.new(tc.outputs["Object"], vo.inputs["Vector"])
    cr = nt.nodes.new("ShaderNodeValToRGB")
    els = cr.color_ramp.elements
    els[0].color = (*srgb("#5d554c"), 1)
    els[1].color = (*srgb("#a39a8c"), 1)
    mid = els.new(0.5)
    mid.color = (*srgb("#7f786f"), 1)
    nt.links.new(vo.outputs["Color"], cr.inputs["Fac"])
    vo2 = nt.nodes.new("ShaderNodeTexVoronoi")
    vo2.feature = "DISTANCE_TO_EDGE"
    vo2.inputs["Scale"].default_value = 22.0
    nt.links.new(tc.outputs["Object"], vo2.inputs["Vector"])
    edge = nt.nodes.new("ShaderNodeMapRange")
    edge.inputs["From Max"].default_value = 0.08
    edge.inputs["To Min"].default_value = 0.55
    nt.links.new(vo2.outputs["Distance"], edge.inputs["Value"])
    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    nt.links.new(cr.outputs["Color"], mul.inputs["A"])
    nt.links.new(edge.outputs["Result"], mul.inputs["B"])
    nt.links.new(mul.outputs["Result"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.35
    nt.links.new(vo2.outputs["Distance"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], nt.nodes["Principled BSDF"].inputs["Normal"])
    return m


def srgb(h):
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(((x + 0.055) / 1.055) ** 2.4 if x > 0.04045 else x / 12.92 for x in c)


MATS = {}


def build_materials():
    MATS["alu_blast"] = principled("alu_blast", srgb("#aab0b7"), 1.0, 0.42)
    MATS["alu_machined"] = principled("alu_machined", srgb("#d7dade"), 1.0, 0.22, aniso=0.4)
    MATS["alu_extrusion"] = principled("alu_extrusion", srgb("#cfd3d8"), 1.0, 0.3)
    MATS["leg_anod"] = principled("leg_anod", srgb("#3b3f45"), 0.85, 0.32)
    MATS["motor"] = principled("motor", srgb("#1c1d20"), 0.6, 0.42)
    MATS["motor_horn"] = principled("motor_horn", srgb("#2e3035"), 0.8, 0.3)
    MATS["pacf"] = principled("pacf", srgb("#26272a"), 0.0, 0.62)
    MATS["steel"] = principled("steel", srgb("#b8bcc2"), 1.0, 0.18)
    MATS["rotor"] = principled("rotor", srgb("#a9adb3"), 1.0, 0.28, aniso=0.6)
    MATS["rubber"] = principled("rubber", srgb("#0e0e0e"), 0.0, 0.82)
    MATS["estop"] = principled("estop", srgb("#e8251a"), 0.0, 0.35, coat=0.6)
    MATS["estop_base"] = principled("estop_base", srgb("#f2c200"), 0.0, 0.4)
    MATS["electronics"] = principled("electronics", srgb("#203a2c"), 0.2, 0.5)
    MATS["battery"] = principled("battery", srgb("#2a3442"), 0.1, 0.5)
    MATS["dock_alu"] = principled("dock_alu", srgb("#c6cbd1"), 1.0, 0.33)
    MATS["dock_black"] = principled("dock_black", srgb("#1e1f22"), 0.7, 0.36)
    MATS["dock_uhmw"] = principled("dock_uhmw", srgb("#eef0ee"), 0.0, 0.45)
    MATS["ramp"] = principled("ramp", srgb("#77746f"), 0.0, 0.88)
    MATS["bump"] = principled("bump", srgb("#f2b705"), 0.0, 0.55)
    MATS["step"] = principled("step", srgb("#5d6167"), 0.0, 0.8)
    # RL 地形
    MATS["concrete"] = noisy("concrete", "#8b8d8f", "#a3a5a6", 0.85, scale=9.0)
    MATS["gravel"] = gravel_mat()
    MATS["ice"] = principled("ice", srgb("#cfe6f2"), 0.0, 0.04, coat=1.0)
    MATS["tile_wet"] = principled("tile_wet", srgb("#6f8796"), 0.0, 0.12, coat=0.6)
    MATS["mat_rubber"] = noisy("mat_rubber", "#2b2d2f", "#35383b", 0.9, scale=40.0)
    # 地板: 淺灰環氧地坪 + 細微雜訊
    fl = principled("floor", srgb("#8e9399"), 0.0, 0.38)
    nt = fl.node_tree
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 18.0
    noise.inputs["Detail"].default_value = 8.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*srgb("#858a90"), 1)
    ramp.color_ramp.elements[1].color = (*srgb("#979ca2"), 1)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    MATS["floor"] = fl


def mat_for_part(part):
    p = part
    if p.startswith(("RS04_MAIN", "RS03_MAIN")):
        return "motor"
    if p.startswith(("RS04_HORN", "RS03_HORN")):
        return "motor_horn"
    if p.startswith(("thigh", "shank", "crank", "coupler")):
        return "leg_anod"
    if "pacf" in p:
        return "pacf"
    if p.startswith("wheel_tire"):
        return "rubber"
    if p.startswith("wheel_spokes") or p.startswith(("bearing", "pin_", "knee_shaft", "shim")):
        return "steel"
    if p.startswith("disc_rotor"):
        return "rotor"
    if p.startswith(("wheel_rim", "wheel_disc", "hub_disc", "knee_yoke", "rs03_mount", "knee_sleeve", "tube_al")):
        return "alu_machined"
    if p.startswith("extrusion"):
        return "alu_extrusion"
    if p.startswith("env_estop"):
        return "estop"
    if p.startswith("env_battery"):
        return "battery"
    if p.startswith("env_"):
        return "electronics"
    return "alu_blast"


GHOST_CACHE = {}


def ghost_mat(base_key, alpha):
    if alpha >= 0.999:
        return MATS[base_key]
    k = (base_key, round(alpha, 2))
    if k in GHOST_CACHE:
        return GHOST_CACHE[k]
    m = MATS[base_key].copy()
    m.name = f"{base_key}_a{int(alpha * 100)}"
    nt = m.node_tree
    out = nt.nodes["Material Output"]
    bsdf = nt.nodes["Principled BSDF"]
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = alpha
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(bsdf.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    GHOST_CACHE[k] = m
    return m


# ------------------------------------------------------------------ 幾何
MESH_DATA = {}


def robot_mesh(name, npz):
    """網格資料共用: 合併重複頂點 + 依角度平滑 (30°), 讓圓柱面光滑、稜邊保持銳利"""
    if name in MESH_DATA:
        return MESH_DATA[name]
    v = npz[name + "__v"]
    f = npz[name + "__f"]
    me = bpy.data.meshes.new(name)
    me.from_pydata(v.tolist(), [], f.tolist())
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bm.to_mesh(me)
    bm.free()
    tmp = bpy.data.objects.new("_tmp", me)
    bpy.context.scene.collection.objects.link(tmp)
    bpy.context.view_layer.update()
    for o in bpy.context.scene.objects:
        if o is not None and o.name in bpy.context.view_layer.objects:
            o.select_set(False)
    bpy.context.view_layer.objects.active = tmp
    tmp.select_set(True)
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(30))
    bpy.data.objects.remove(tmp)
    bpy.context.view_layer.update()
    MESH_DATA[name] = me
    return me


def mat44(pos, quat):
    q = Quaternion((quat[0], quat[1], quat[2], quat[3]))
    M = q.to_matrix().to_4x4()
    M.translation = Vector(pos)
    return M


LOGS = {}


def load_log(name):
    if name not in LOGS:
        z = np.load(os.path.join(LOG, name + ".npz"))
        meta = json.load(open(os.path.join(LOG, name + ".json"), encoding="utf-8"))
        LOGS[name] = (z["t"], z["pos"], z["quat"], meta)
    return LOGS[name]


def explode_offset(part, y_world):
    """拆解圖: 世界座標位移 (m)。機身殼板往外、頂板/層板往上、輪組往外側"""
    side = 1.0 if y_world > 0 else -1.0
    if part.startswith(("body_plate_top", "handle_top", "env_estop")):
        return (0, 0, 0.55)
    if part.startswith(("body_shelf", "env_jetson", "env_dcdc", "env_can", "env_imu", "bracket_3030")):
        return (0, 0, 0.30)
    if part == "body_panel_front":
        return (0.42, 0, 0)
    if part == "body_panel_fb":
        return (-0.42, 0, 0)
    if part.startswith(("wheel_tire", "wheel_rim", "wheel_spokes", "hub_disc")):
        return (0, 0.34 * side, 0)
    if part.startswith(("disc_rotor",)):
        return (0, 0.22 * side, 0)
    if part.startswith(("wheel_disc_adapter", "RS03_HORN")):
        return (0, 0.12 * side, 0)
    return (0, 0, 0)


def add_robot(npz, logname, t, alpha, coll, smooth_done, explode=False):
    T, P, Q, meta = load_log(logname)
    i = int(np.argmin(np.abs(T - t)))
    bodies = meta["bodies"]
    for g in meta["geoms"]:
        b = bodies.index(g["body"])
        Mb = mat44(P[i, b], Q[i, b])
        Mg = mat44(g["pos"], g["quat"])
        me = robot_mesh(g["mesh"], npz)
        ob = bpy.data.objects.new(f"{g['mesh']}@{t:.1f}", me)
        Mw = Mb @ Mg
        if explode:
            off = explode_offset(g["mesh"], Mw.translation.y)
            Mw = Matrix.Translation(Vector(off)) @ Mw
        ob.matrix_world = Mw
        mk = mat_for_part(g["mesh"])
        if len(me.materials) == 0:
            me.materials.append(MATS[mk])
        ob.material_slots[0].link = "OBJECT"
        ob.material_slots[0].material = ghost_mat(mk, alpha)
        if alpha < 0.999:
            ob.visible_shadow = alpha > 0.45
        coll.objects.link(ob)
    return P[i, 0]


def import_stl(path, mat, coll):
    bpy.ops.wm.stl_import(filepath=path, global_scale=0.001)
    ob = bpy.context.selected_objects[0]
    for c in ob.users_collection:
        c.objects.unlink(ob)
    coll.objects.link(ob)
    ob.data.materials.append(mat)
    for p in ob.data.polygons:
        p.use_smooth = False
    return ob


def build_dock(coll):
    obs = []
    for fn in sorted(os.listdir(DOCK_STL)):
        if not fn.endswith(".stl"):
            continue
        if "rubber" in fn:
            mk = "rubber"
        elif "guide" in fn or "stop" in fn:
            mk = "dock_black"
        else:
            mk = "dock_alu"
        obs.append(import_stl(os.path.join(DOCK_STL, fn), MATS[mk], coll))
    return obs


def box(name, center, half, euler, mat, coll):
    me = bpy.data.meshes.new(name)
    hx, hy, hz = half
    vs = [(sx * hx, sy * hy, sz * hz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    fs = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    me.from_pydata(vs, [], fs)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    ob.location = center
    ob.rotation_euler = euler
    me.materials.append(mat)
    coll.objects.link(ob)
    bev = ob.modifiers.new("bevel", "BEVEL")
    bev.width = 0.004
    bev.segments = 2
    return ob


def build_terrain(coll, meta):
    T = meta["meta"]["terrain"]
    a = math.radians(meta["meta"]["ramp_deg"])
    L, Lt, th = T["L_ramp"], T["L_top"], 0.10
    x0 = T["x_ramp"]
    H = L * math.sin(a)
    run = L * math.cos(a)
    box("ramp_up", (x0 + run / 2 - math.sin(a) * th / 2, 0, H / 2 - math.cos(a) * th / 2),
        (L / 2 + 0.005, 0.75, th / 2), (0, -a, 0), MATS["ramp"], coll)
    xt = x0 + run
    box("ramp_top", (xt + Lt / 2, 0, H / 2), (Lt / 2, 0.75, H / 2), (0, 0, 0), MATS["ramp"], coll)
    xd = xt + Lt
    box("ramp_down", (xd + run / 2 + math.sin(a) * th / 2, 0, H / 2 - math.cos(a) * th / 2),
        (L / 2 + 0.005, 0.75, th / 2), (0, a, 0), MATS["ramp"], coll)
    # 減速丘 (半圓柱 r 3 cm)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.03, depth=1.5, vertices=48,
                                        location=(T["x_bump"], 0, 0), rotation=(math.pi / 2, 0, 0))
    cy = bpy.context.active_object
    for c in cy.users_collection:
        c.objects.unlink(cy)
    coll.objects.link(cy)
    cy.data.materials.append(MATS["bump"])
    for p in cy.data.polygons:
        p.use_smooth = True
    xs = T["x_step"]
    box("step", (xs + 0.3, 0, 0.01), (0.3, 0.75, 0.01), (0, 0, 0), MATS["step"], coll)


ROW_MAT = {"gravel_s": "gravel", "gravel_m": "gravel", "gravel_l": "gravel", "rough": "gravel"}


def resolve_t(logname, t):
    """數字 → 秒; "apex1" / "t0_1" / "land1" → 第 1 次跳躍的事件時刻; (名稱, 偏移) → 事件 + 偏移"""
    off = 0.0
    if isinstance(t, (tuple, list)):
        t, off = t
    if isinstance(t, (int, float)):
        return float(t) + off
    ev = [e for e in load_log(logname)[3]["meta"].get("events", []) if e.get("t_apex") is not None]
    key, k = t.rsplit("_", 1) if "_" in t else (t[:-1], t[-1])
    e = ev[int(k)]
    return float({"apex": e["t_apex"], "t0": e["t0"], "land": e["t_land"] or e["t_apex"]}[key]) + off


def base_pose(logname, t):
    T, P, Q, meta = load_log(logname)
    i = int(np.argmin(np.abs(T - t)))
    q = Quaternion(Q[i, 0])
    fwd = q @ Vector((1, 0, 0))
    yaw = math.atan2(fwd.y, fwd.x)
    return Vector(P[i, 0]), yaw


def build_rl_scene(coll, logname):
    meta = load_log(logname)[3]["meta"]
    tm = meta.get("terrain")
    if tm:
        z = np.load(os.path.join(LOG, tm["file"]))
        H, x0, y0, r, rows = z["H"], float(z["x0"]), float(z["y0"]), float(z["res"]), z["rows"]
        ny, nx = H.shape
        xs, ys = x0 + r * np.arange(nx), y0 + r * np.arange(ny)
        X, Y = np.meshgrid(xs, ys)
        verts = np.stack([X.ravel(), Y.ravel(), H.ravel()], 1)
        idx = np.arange(ny * nx).reshape(ny, nx)
        faces = np.stack([idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()], 1)
        me = bpy.data.meshes.new("terrain")
        me.from_pydata(verts.tolist(), [], faces.tolist())
        names = sorted({ROW_MAT.get(str(rw), "concrete") for rw in rows})
        for n in names:
            me.materials.append(MATS[n])
        fr = np.repeat(np.array([names.index(ROW_MAT.get(str(rw), "concrete")) for rw in rows[:-1]]), nx - 1)
        me.polygons.foreach_set("material_index", fr.astype(np.int32))
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
        ob = bpy.data.objects.new("terrain", me)
        coll.objects.link(ob)
        for k, (cx, cy, hx, hy, mu) in enumerate(tm.get("boxes", [])):
            mk = "ice" if mu < 0.25 else "tile_wet" if mu < 0.6 else "mat_rubber"
            box(f"fric{k}", (cx, cy, -0.01), (hx - 0.003, hy - 0.003, 0.01), (0, 0, 0), MATS[mk], coll)
        for (dx, dy) in tm.get("docks", []):
            for ob in build_dock(coll):
                ob.location.x += dx
                ob.location.y += dy
    for k, f in enumerate(meta.get("obstacles", [])):
        if f["kind"] == "plat":
            box(f"stair{k}", (f["x"], f["y"], f["val"] / 2), (f["hx"], f["hx"], f["val"] / 2), (0, 0, f["yaw"]),
                MATS["step"], coll)


def setup_world(res, samples):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 6
    sc.cycles.transparent_max_bounces = 24
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 50 if PREVIEW else 100
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    # 攝影棚: 均勻中性灰環境光 (地平線與地板融合, 不出現天空色帶)
    w = bpy.data.worlds.new("world")
    sc.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (*srgb("#b4b9be"), 1.0)
    bg.inputs[1].default_value = 0.55


def add_lights(coll, center):
    cx = center[0]
    def area(name, loc, size, energy, color=(1, 1, 1)):
        ld = bpy.data.lights.new(name, "AREA")
        ld.size = size
        ld.energy = energy
        ld.color = color
        ob = bpy.data.objects.new(name, ld)
        ob.location = loc
        d = Vector((cx, 0, 0.45)) - Vector(loc)
        ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        coll.objects.link(ob)
    area("key", (cx + 2.2, -2.6, 3.2), 2.5, 380, (1.0, 0.96, 0.92))
    area("fill", (cx - 3.0, -1.5, 1.6), 3.0, 90, (0.9, 0.95, 1.0))
    area("rim", (cx - 1.0, 2.8, 2.6), 2.0, 300)
    sd = bpy.data.lights.new("sun", "SUN")
    sd.energy = 0.9
    sd.angle = math.radians(6)
    so = bpy.data.objects.new("sun", sd)
    so.rotation_euler = (math.radians(50), 0, math.radians(35))
    coll.objects.link(so)


def add_camera(coll, loc, target, lens):
    cd = bpy.data.cameras.new("cam")
    cd.lens = lens
    cd.dof.use_dof = True
    cd.dof.aperture_fstop = 5.6
    ob = bpy.data.objects.new("cam", cd)
    ob.location = loc
    d = Vector(target) - Vector(loc)
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    cd.dof.focus_distance = d.length
    coll.objects.link(ob)
    bpy.context.scene.camera = ob


def render_shot(shot, npz):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    MATS.clear(); GHOST_CACHE.clear(); MESH_DATA.clear()
    build_materials()
    coll = bpy.context.scene.collection
    setup_world(shot["res"], 24 if PREVIEW else 96)
    # 地板
    bpy.ops.mesh.primitive_plane_add(size=600, location=(0, 0, -0.004 if shot["scene"] == "rl" else 0.0))   # rl: 避免與高度場 z=0 共面
    fl = bpy.context.active_object
    fl.data.materials.append(MATS["floor"])
    if shot["scene"] == "dock":
        build_dock(coll)
    elif shot["scene"] == "studio":
        pass
    elif shot["scene"] == "rl":
        build_rl_scene(coll, shot["robots"][0][0])
    else:
        _, _, _, meta = load_log("terrain_run")
        build_terrain(coll, meta)
    xs = []
    for (lg, t, a) in shot["robots"]:
        xs.append(add_robot(npz, lg, resolve_t(lg, t), a, coll, None, explode=shot.get("explode", False)))
    cam = shot.get("cam")
    if "cam_rel" in shot:
        lg, ta = shot["anchor"]
        p, yaw = base_pose(lg, resolve_t(lg, ta))
        f_, l_, u_, look_h, lens = shot["cam_rel"]
        c, s_ = math.cos(yaw), math.sin(yaw)
        gz = p.z - 0.55                                   # 參考地面高 ≈ 機身高 − 0.55 m (站姿)
        cam = ((p.x + c * f_ - s_ * l_, p.y + s_ * f_ + c * l_, gz + u_), (p.x, p.y, gz + look_h), lens)
    add_lights(coll, Vector(cam[1]))
    add_camera(coll, *cam)
    path = os.path.join(OUT, shot["name"] + ("_preview" if PREVIEW else "") + ".png")
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print("RENDERED", path, flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    npz = np.load(os.path.join(HERE, "cache", "robot_meshes.npz"))
    for s in SHOTS:
        if ONLY and s["name"] not in ONLY:
            continue
        missing = [lg for lg, _, _ in s["robots"] if not os.path.exists(os.path.join(LOG, lg + ".npz"))]
        if missing:
            print("SKIP", s["name"], "(缺 log:", ", ".join(sorted(set(missing))) + "; 用 sim/rl/record.py 錄製)", flush=True)
            continue
        try:
            render_shot(s, npz)
        except (IndexError, KeyError) as e:
            print("SKIP", s["name"], "(事件不存在:", e, ")", flush=True)


main()
