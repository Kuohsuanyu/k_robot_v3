"""Blender 4.4 擬真渲染: 用 MuJoCo 模擬軌跡 (sim/mujoco/log/*.npz) 擺放機器人, Cycles CPU 出圖 → docs/figures/render/

用法:
    "C:/Program Files/Blender Foundation/Blender 4.4/blender.exe" -b --factory-startup -P render_sim.py -- [--preview] [--only name1,name2]

鏡頭清單在 SHOTS; 每個鏡頭可放多個時間點的機器人 (多重曝光: 前面幾個半透明 = 移動軌跡, 最後一個不透明)。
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
    for fn in sorted(os.listdir(DOCK_STL)):
        if not fn.endswith(".stl"):
            continue
        if "rubber" in fn:
            mk = "rubber"
        elif "guide" in fn or "stop" in fn:
            mk = "dock_black"
        else:
            mk = "dock_alu"
        import_stl(os.path.join(DOCK_STL, fn), MATS[mk], coll)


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
    bpy.ops.mesh.primitive_plane_add(size=600, location=(0, 0, 0))
    fl = bpy.context.active_object
    fl.data.materials.append(MATS["floor"])
    if shot["scene"] == "dock":
        build_dock(coll)
    elif shot["scene"] == "studio":
        pass
    else:
        _, _, _, meta = load_log("terrain_run")
        build_terrain(coll, meta)
    xs = []
    for (lg, t, a) in shot["robots"]:
        xs.append(add_robot(npz, lg, t, a, coll, None, explode=shot.get("explode", False)))
    add_lights(coll, Vector(shot["cam"][1]))
    add_camera(coll, *shot["cam"])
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
        render_shot(s, npz)


main()
