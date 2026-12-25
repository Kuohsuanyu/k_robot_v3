# 電控影片與模擬圖（Blender 執行）：blender -b --factory-startup -P elecfilm.py -- <零件資料夾 parts/*.npz> <placement.json> <board.png> <輸出資料夾> <鏡頭,…> [--res 1920x1080] [--spp 48] [--step 1] [--peek]
# 座標：機器人（前 +x、左 +y、上 +z，公尺）＝ CAD（前 −x、上 +y、左 +z，mm）
import bpy, sys, os, re, json, math, time
import numpy as np
from mathutils import Vector, Matrix
A = sys.argv[sys.argv.index("--") + 1:]; opt = lambda k, d: A[A.index(k) + 1] if k in A else d
PARTS, PLACE, BOARD, OUT, NAMES = A[0], A[1], A[2], A[3], A[4].split(","); H = os.path.dirname(os.path.abspath(__file__)); MOD = os.path.join(H, "..", "model"); EM = os.path.join(H, "..", "electronics", "mesh"); W_, H_ = [int(v) for v in opt("--res", "1920x1080").split("x")]; t0 = time.time(); FPS = 30
C2R = Matrix(((-.001, 0, 0, 0), (0, 0, .001, 0), (0, .001, 0, 0), (0, 0, 0, 1))); bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; add = S.collection.objects.link
def smooth(me, deg): me.shade_smooth(); me.set_sharp_from_angle(angle=math.radians(deg))
ease = lambda x: (lambda u: u * u * (3 - 2 * u))(min(1., max(0., x)))

def shader(name, base, rough=.4, metal=0., em=None, es=0., alpha=1.):
    m = bpy.data.materials.new(name); m.use_nodes = True; p = m.node_tree.nodes["Principled BSDF"]; p.inputs["Base Color"].default_value = (*base, 1); p.inputs["Roughness"].default_value = rough; p.inputs["Metallic"].default_value = metal; p.inputs["Alpha"].default_value = alpha
    if em: p.inputs["Emission Color"].default_value = (*em, 1); p.inputs["Emission Strength"].default_value = es
    return m
g = lambda *c: tuple(v ** 2.2 for v in c)
M = dict(white=shader("white", g(.93, .94, .95), .3), graphite=shader("graphite", g(.16, .17, .19), .45), accent=shader("accent", g(1., .45, .08), .35), alu=shader("alu", g(.74, .77, .81), .32, .95), motor=shader("motor", g(.10, .10, .11), .35, .6), steel=shader("steel", g(.45, .47, .5), .3, 1.), rubber=shader("rubber", g(.06, .06, .06), .85), green=shader("green", g(.10, .36, .22), .5), tube=shader("tube", g(.09, .09, .1), .3, .1), battery=shader("battery", g(.13, .15, .19), .5), new=shader("new", g(.22, .25, .30), .42), bracket=shader("bracket", g(.22, .25, .30), .42), imu=shader("imu", g(.16, .42, .86), .35), mark=shader("mark", g(1., .55, .12), .4, 0, g(1., .5, .1), .8), markd=shader("markd", g(.05, .05, .06), .5), jpcb=shader("jpcb", g(.07, .16, .11), .45), fin=shader("fin", g(.13, .13, .14), .35, .5), ghost=shader("ghost", g(.25, .75, 1.), .3, 0, g(.25, .75, 1.), .12, .13), ghoste=shader("ghoste", g(.35, .85, 1.), .3, 0, g(.35, .85, 1.), 2.2), screw=shader("screw", g(.62, .64, .67), .28, 1.), brass=shader("brass", g(.86, .68, .32), .3, 1.),
         term=shader("term", g(.16, .62, .32), .4), black=shader("black", g(.05, .05, .06), .4), silver=shader("silver", g(.8, .82, .84), .25, 1.), cap=shader("cap", g(.75, .77, .8), .25, .9), fuse=shader("fuse", g(.12, .35, .85), .3))
COL = lambda f: "white" if "K1_box" in f or "lid" in f else "motor" if f.startswith("ball_RS") else "battery" if "battery_90" in f else "accent" if f.startswith(("v7_26", "ball_seat")) else "graphite"
def obj(nm, V, F, mat, sm=True):
    me = bpy.data.meshes.new(nm); me.from_pydata(V.tolist(), [], F.tolist()); me.materials.append(mat); o = bpy.data.objects.new(nm, me); add(o)
    if sm: smooth(me, 30)
    return o
G = dict(body=[], lid=[], top=[], add=[], imu=[], jet=[], dock=[], board=[], stand=[], ebox=[], arm=[], legs=[])
for i, e in enumerate(json.load(open(PLACE, encoding="utf-8"))):      # 箱體、電池、面板件（舊的電控托板不放）
    f, gr = e["file"], e["grp"]
    if gr not in ("箱體", "電池支架", "後面板接口件", "傳接球臂") and not gr.startswith("髖座"): continue
    q = np.load(os.path.join(PARTS, f + ".npz")); T = Matrix([[e["ex"][k], e["ey"][k], e["ez"][k], e["t"][k]] for k in range(3)] + [[0, 0, 0, 1]]); o = obj(f, q["v"], q["f"], M[COL(f)]); o.matrix_world = C2R @ T; G["lid" if "lid" in f or gr == "傳接球臂" else "body"].append(o)
cur = None; root = {}; HP, KN = math.radians(30), math.radians(-60)
def rot(a): return Matrix.Rotation(a, 4, "Y")
for l in open(os.path.join(MOD, "k1_v7_arm.xml"), encoding="utf-8").read().split("\n"):      # 腿、手臂用模擬模型的外觀
    b = re.search(r'<body name="([^"]+)"', l); cur = b.group(1) if b else cur; gq = re.search(r'class="visual" mesh="([^"]+)" rgba="([^"]+)"', l)
    if b: p = [float(v) for v in re.search(r' pos="([^"]+)"', l).group(1).split()]; root[cur] = p
    if not gq or cur == "base_link": continue
    nm = gq.group(1); k = nm.split("_")[-1]; ps = re.search(r'visual".* pos="([^"]+)"', l); loc = [float(v) for v in ps.group(1).split()] if ps else (0, 0, 0); bpy.ops.wm.stl_import(filepath=os.path.join(MOD, "meshes", nm + ".stl")); o = bpy.context.object; o.data.materials.clear(); o.data.materials.append(M.get(k, M["graphite"])); smooth(o.data, 35)
    s = cur[-1]
    if cur.startswith(("thigh", "shank", "wheel")):
        X = Matrix.Translation(root["thigh_" + s]) @ rot(HP)
        if not cur.startswith("thigh"): X = X @ Matrix.Translation(root["shank_" + s]) @ rot(KN)
        if cur.startswith("wheel"): X = X @ Matrix.Translation(root["wheel_" + s])
        o.matrix_world = X @ Matrix.Translation(loc); G["legs"].append(o)
    else: o.matrix_world = Matrix.Translation(loc); G["arm"].append(o); o["arm"] = cur
def stl(nm, mat, grp):
    bpy.ops.wm.stl_import(filepath=os.path.join(EM, nm + ".stl")); o = bpy.context.object; o.data.materials.clear(); o.data.materials.append(M[mat]); smooth(o.data, 30); o.matrix_world = C2R.copy(); G[grp].append(o); return o
stl("E1_dock_PA6CF", "accent", "dock"); stl("ref_dowels", "steel", "dock"); stl("mark_dock", "markd", "dock"); stl("E2_jetson_tray_PA6CF", "new", "jet"); stl("mark_tray", "mark", "jet"); stl("ref_posts_low", "alu", "jet"); [stl("ref_scr_" + k, "screw", v) for k, v in (("tray", "jet"), ("imu", "imu"), ("top", "top"), ("board", "board"))]; stl("E6_imu_clamp_PA6CF", "new", "imu"); stl("E3_imu_deck_PA6CF", "new", "imu"); stl("mark_imu", "mark", "imu"); stl("ref_posts_up", "alu", "imu"); stl("E5_upper_deck_PA6CF", "new", "top"); stl("mark_top", "mark", "top"); stl("ref_IMU_AGM610", "imu", "imu"); stl("E4_board_stand_PA6CF", "bracket", "stand")
def cbox(x0, x1, y0, y1, z0, z1, mat, grp, bev=0.):      # CAD 座標的方塊
    bpy.ops.mesh.primitive_cube_add(size=1); o = bpy.context.object; o.data.materials.append(M[mat]); o.matrix_world = C2R @ Matrix.Translation(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)) @ Matrix.Diagonal((x1 - x0, y1 - y0, z1 - z0, 1)); G[grp].append(o)
    if bev: o.data.transform(Matrix.Diagonal((x1 - x0, y1 - y0, z1 - z0, 1))); o.matrix_world = C2R @ Matrix.Translation(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)); md = o.modifiers.new("b", "BEVEL"); md.width = bev; md.segments = 3
    return o
# Jetson Orin Nano Super 開發套件：示意外形（底板、模組、風扇散熱片、接頭），不是官方模型。先照接頭朝 −z 畫，最後整組轉成接頭朝前
nj = len(G["jet"])
J0 = 266.; cbox(-50, 50, J0, J0 + 1.6, -39.5, 39.5, "jpcb", "jet"); cbox(-35, 35, J0 + 5, J0 + 6.4, -10, 36, "jpcb", "jet")
for k in range(15): cbox(-29 + k * 4., -27.4 + k * 4., J0 + 9, J0 + 26, -9, 35, "fin", "jet")
cbox(-30, 30, J0 + 6.4, J0 + 9.5, -9, 35, "fin", "jet"); cbox(-22, 22, J0 + 24, J0 + 31, -9, 35, "black", "jet", 1.5)
bpy.ops.mesh.primitive_torus_add(major_radius=19, minor_radius=1.2, major_segments=64); o = bpy.context.object; o.data.materials.append(M["fin"]); o.matrix_world = C2R @ Matrix.Translation((0, J0 + 31, 13)) @ Matrix.Rotation(math.pi / 2, 4, "X"); G["jet"].append(o)
for k in range(9):
    a = k * math.tau / 9; bpy.ops.mesh.primitive_cube_add(size=1); o = bpy.context.object; o.data.materials.append(M["fin"]); o.matrix_world = C2R @ Matrix.Translation((11 * math.cos(a), J0 + 31, 13 + 11 * math.sin(a))) @ Matrix.Rotation(-a, 4, "Y") @ Matrix.Rotation(.5, 4, "X") @ Matrix.Diagonal((13, .8, 5, 1)); G["jet"].append(o)
for x0, x1, h, mt in ((-46, -37, 11, "black"), (-33, -15, 7, "silver"), (-12, 3, 16, "silver"), (6, 21, 16, "silver"), (24, 40, 13.5, "silver"), (42, 49, 3.4, "silver")): cbox(x0, x1, J0 + 1.6, J0 + 1.6 + h, -46, -28, mt, "jet", .5); cbox(x0 + 1.2, x1 - 1.2, J0 + 2.4, J0 + 1 + h, -46.3, -45, "black", "jet")
JM = C2R @ Matrix(((0, 0, 1, -11.5), (0, 1, 0, 0), (-1, 0, 0, -35), (0, 0, 0, 1))) @ C2R.inverted()
for o in G["jet"][nj:]: o.matrix_world = JM @ o.matrix_world
# 之後加裝的東西（舉例，不是實際零件）
T2 = 334.; cbox(-20, 25, T2, T2 + 12, -80, -50, "black", "add", 1.5); cbox(-14, 19, T2 + 12, T2 + 12.4, -74, -56, "silver", "add"); cbox(5, 45, T2, T2 + 9, -22, 8, "imu", "add", 1.5); cbox(-46, -28, T2, T2 + 10, -84, -56, "term", "add", 1.)
# 電控箱預留空間（尺寸未定，只畫最大範圍）
EB = json.load(open(os.path.join(EM, "..", "ebox.json"), encoding="utf-8"))["max"]; cbox(*EB, "ghost", "ebox")
for a in range(3):
    for u in (0, 1):
        for v in (0, 1): q = [[EB[0], EB[1]], [EB[2], EB[3]], [EB[4], EB[5]]]; b, c = [k for k in range(3) if k != a]; mb, mc = q[b][u], q[c][v]; q[b] = [mb - .6, mb + .6]; q[c] = [mc - .6, mc + .6]; cbox(*q[0], *q[1], *q[2], "ghoste", "ebox")

# ---------- 訊號板：上表面貼 KiCad 算圖，高的零件用簡單形狀（高度為估計） ----------
TH = math.radians(90); ZL, YL = 44.5, 272.; ex = Vector((-1, 0, 0)); n = Vector((0, math.sin(TH), -math.cos(TH))); up = Vector((0, math.cos(TH), math.sin(TH))); C0 = Vector((0, YL + 50 * math.cos(TH), ZL + 50 * math.sin(TH))); B2C = Matrix((( *(ex[0], up[0], n[0]), C0[0]), (*(ex[1], up[1], n[1]), C0[1]), (*(ex[2], up[2], n[2]), C0[2]), (0, 0, 0, 1))); B2R = C2R @ B2C
im = bpy.data.images.load(os.path.abspath(BOARD)); pm = shader("pcb", (1, 1, 1), .38); N, L = pm.node_tree.nodes, pm.node_tree.links; tx = N.new("ShaderNodeTexImage"); tx.image = im; L.new(tx.outputs[0], N["Principled BSDF"].inputs["Base Color"]); edge = shader("pcbedge", g(.12, .2, .12), .5)
def block(x0, y0, x1, y1, h, mat, top=False, z=1.6):      # 板圖座標（左上原點 mm）
    V = [(x - 80, 50 - y, w) for w in (z, z + h) for x, y in ((x0, y1), (x1, y1), (x1, y0), (x0, y0))]; F = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]; me = bpy.data.meshes.new("b"); me.from_pydata(V, [], F); me.materials.append(mat); me.materials.append(pm); uv = me.uv_layers.new()
    for p in me.polygons:
        for li in p.loop_indices: v = me.vertices[me.loops[li].vertex_index].co; uv.data[li].uv = ((v.x + 80) / 160, (v.y + 50) / 100)
    if top: me.polygons[1].material_index = 1
    o = bpy.data.objects.new("b", me); add(o); o.matrix_world = B2R; G["board"].append(o); return o
def cyl(x, y, r, z0, z1, mat, ax="z"):
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=z1 - z0, vertices=40); o = bpy.context.object; o.data.materials.append(mat); smooth(o.data, 40); R = Matrix() if ax == "z" else Matrix.Rotation(math.pi / 2, 4, "X" if ax == "y" else "Y"); o.matrix_world = B2R @ Matrix.Translation((x - 80, 50 - y, (z0 + z1) / 2)) @ R; G["board"].append(o); return o
block(0, 0, 160, 100, 1.6, edge, True, 0.)
def term(x0, y0, x1, y1, h, n, side, r):                  # 螺絲端子：上面螺絲、側面出線孔
    block(x0, y0, x1, y1, h, M["term"])
    for i in range(n):
        f = (i + .5) / n; x, y = (x0 + (x1 - x0) * f, (y0 + y1) / 2) if side in "ud" else ((x0 + x1) / 2, y0 + (y1 - y0) * f); cyl(x, y, r, 1.6 + h - .2, 1.6 + h + .05, M["black"]); cyl(x, y, r * .82, 1.6 + h, 1.6 + h + .2, M["silver"])
        a, b = dict(u=(x, y0), d=(x, y1), l=(x0, y), r=(x1, y))[side]; block(a - (r * .8 if side in "ud" else .1), b - (r * .8 if side in "lr" else .1), a + (r * .8 if side in "ud" else .1), b + (r * .8 if side in "lr" else .1), h * .42, M["black"], z=1.6 + h * .1)
term(.6, 44, 13.2, 63.2, 18, 2, "l", 2.9)
for k in range(4): term(28.8 + 16 * k, .2, 39.2 + 16 * k, 9.8, 10, 2, "u", 1.8); term(29.1 + 13 * k, 92.7, 36.9 + 13 * k, 99.8, 8.6, 2, "d", 1.35); term(153, 16.2 + 20 * k, 160, 27.8 + 20 * k, 8.6, 3, "r", 1.35)
term(82.2, 92.7, 93.8, 99.8, 8.6, 3, "d", 1.35); block(20.2, 43.6, 39.8, 48.4, 7.5, M["black"]); block(21, 44.4, 39, 47.6, 12, M["fuse"], z=7.6)
for x in (33.5, 47.5): block(x - 5.3, 30.7, x + 5.3, 41.3, 1., M["black"]); cyl(x, 36, 5, 2.6, 12.1, M["cap"])
for b in ((67.3, 55.8, 77.6, 67.2, 4, 1), (99.5, .05, 108.7, 8.2, 3.2, 1), (116, 27, 124, 35, 1.4, 1), (116, 69, 124, 77, 1.4, 1), (101.5, 24.2, 106.5, 29.5, 1.5, 1), (58.4, 41, 67, 47.2, 2.4, 1), (45, 42.8, 51.4, 49, 2.3, 1), (109.5, 43, 116, 48, 2.6, 1), (109.5, 85, 116, 90, 2.6, 1)) + tuple((137, 19.4 + 20 * k, 141, 24.6 + 20 * k, 1.5, 1) for k in range(4)): block(*b[:5], M["black"], True)
LEDS = [(31.9 + 16 * k, 18, 1) for k in range(4)] + [(35 + 13 * k - 8, 80, 1) for k in range(4)] + [(87.5, 60, 1), (71.5, 38, 1), (98, 40.4, 1), (118.5, 38.4, 2), (118.5, 80.4, 2)]; lm = [shader("led", (0, 0, 0), .4, 0, (.55, .95, 1.), 30.), shader("ledrx", (0, 0, 0), .4, 0, (.55, .95, 1.), 30.)]
for x, y, k in LEDS: block(x - .9, y - .5, x + .9, y + .5, .8, lm[k - 1])

# ---------- 場景 ----------
w = bpy.data.worlds.new("w"); S.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.010, .014, .022, 1)
def area(loc, tgt, size, e, col=(1, 1, 1), sy=None):
    l = bpy.data.lights.new("a", "AREA"); l.energy = e; l.size = size; l.color = col
    if sy: l.shape = "RECTANGLE"; l.size_y = sy
    o = bpy.data.objects.new("a", l); o.location = loc; o.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); add(o); o.visible_camera = False; return o
area((.2, 0, 3.2), (0, 0, 0), 2.4, 90, (.94, .97, 1.)); area((1.8, -1.6, 1.4), (0, 0, .2), 1.2, 55, (1., .86, .7)); area((-1.4, 1.9, 1.2), (0, 0, .2), 1.4, 75, (.45, .7, 1.)); area((1.5, 2.2, 1.0), (0, 0, .1), 1.2, 38)
WZ = (Matrix.Translation(root["thigh_L"]) @ rot(HP) @ Matrix.Translation(root["shank_L"]) @ rot(KN) @ Matrix.Translation(root["wheel_L"])).translation.z - .2945
fl = shader("floor", (.018, .021, .028), .22); me = bpy.data.meshes.new("fl"); me.from_pydata([(-30, -30, WZ), (30, -30, WZ), (30, 30, WZ), (-30, 30, WZ)], [], [(0, 1, 2, 3)]); me.materials.append(fl); add(bpy.data.objects.new("fl", me))
cd = bpy.data.cameras.new("c"); cam = bpy.data.objects.new("c", cd); add(cam); S.camera = cam; cd.clip_start = .01; cd.dof.use_dof = True
R = S.render; R.resolution_x, R.resolution_y = W_, H_; S.view_settings.view_transform = "AgX"; S.view_settings.look = "AgX - Medium High Contrast"; R.image_settings.file_format = "JPEG"; R.image_settings.quality = 95; R.engine = "CYCLES"; C = S.cycles; C.samples = int(opt("--spp", 48)); C.use_denoising = True; C.denoiser = "OPTIX"; C.device = "GPU"; C.max_bounces = 6; C.use_adaptive_sampling = True; R.use_persistent_data = True; pr = bpy.context.preferences.addons["cycles"].preferences; pr.compute_device_type = "OPTIX"; pr.get_devices(); [setattr(d, "use", d.type == "OPTIX") for d in pr.devices]
BASE = {o: o.matrix_world.copy() for k in G for o in G[k]}
def shift(k, v):
    for o in G[k]: o.matrix_world = Matrix.Translation(v) @ BASE[o]
def show(k, on):
    for o in G[k]: o.hide_render = not on
def alpha(mat, a): M[mat].node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value = a
bp = lambda x, y, z=0.: tuple(B2R @ Vector((x - 80, 50 - y, z)))      # 板圖座標 → 世界
# 鏡頭：cam [[u, 看的點 x,y,z, 方位角, 仰角, 距離, 焦距]]；pin 世界座標；act 每格動作
def a_hero(t, T): show("lid", True); show("arm", True); show("ebox", False); show("add", False)
def a_open(t, T):
    k = ease((t - .7) / 1.3); show("arm", False); show("ebox", False); show("add", False); [setattr(o, "hide_render", k > .985) for o in G["lid"]]; shift("lid", (0, 0, .34 * k))
def a_board(t, T): show("arm", False); show("lid", False); show("ebox", False); show("add", False); lm[1].node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 30. if int(t * 9) % 2 else 2.
def up(k, h, a, b, t): shift(k, (0, 0, h * ease((t - a) / (b - a))))
def a_plan(t, T): a_board(t, T); show("ebox", True); up("top", .30, .3, 1.5, t); show("top", t < 1.5)      # 第二層先拿開，看得到 IMU
def a_flat(t, T): a_board(t, T); show("ebox", True); show("top", False)
def a_swap(t, T): a_board(t, T); up("top", .27, .4, 1.5, t); up("imu", .17, 1.2, 2.3, t); up("jet", .09, 2.0, 3.0, t); up("board", .09, 2.8, 3.8, t)
def a_deck(t, T): a_board(t, T); shift("top", (0, 0, .10 * (1 - ease((t - .3) / 1.1)))); k = 1 - ease((t - 1.7) / 1.1); show("add", t > 1.7); shift("add", (0, 0, .12 * k))
def a_mark(t, T):
    a_board(t, T); k = .20 * (1 - ease((t - .4) / 2.2)); [shift(q, (0, 0, k)) for q in ("top", "imu", "jet")]
def a_apart(t, T): a_board(t, T); show("ebox", True); shift("top", (0, 0, .235)); shift("imu", (0, 0, .15)); shift("jet", (0, 0, .075)); shift("board", (0, 0, .085))
bc = bp(80, 50)
eb = lambda x, y, z: (-(EB[0] + (EB[1] - EB[0]) * x) / 1000, (EB[4] + (EB[5] - EB[4]) * z) / 1000, (EB[2] + (EB[3] - EB[2]) * y) / 1000)
SH = dict(
    e_hero=dict(sec=3.6, act=a_hero, cam=[[0, 0, 0, -.24, 52, 9, 2.95, 45], [1, 0, 0, -.12, 30, 14, 2.5, 45]]),
    e_open=dict(sec=3.6, act=a_open, cam=[[0, 0, 0, .28, 20, 24, 1.75, 45], [1, 0, .03, .28, -16, 47, 1.25, 45]]),
    e_plan=dict(sec=7.4, act=a_plan, cam=[[0, .01, 0, .29, -28, 56, .98, 45], [1, .01, 0, .29, -4, 68, .88, 45]], pin=dict(imu=(0, 0, .3255), jet=(.058, -.035, .280), brd=bp(100, 45, 2), box=eb(.4, 1, .5))),
    e_board=dict(sec=6.6, act=a_board, cam=[[0, *bc, -34, 58, .56, 50], [1, *bc, -8, 62, .50, 50]], pin=dict(p12=bp(6, 53, 18), can=bp(156, 44, 9), usb=bp(104, 3, 3), v5=bp(52, 96, 9), led=bp(47.9, 18, 1), gl=bp(75, -13, 5), gr=bp(75, 113, 5))),
    e_deck=dict(sec=5.6, act=a_deck, cam=[[0, .01, -.02, .335, 34, 30, .80, 48], [1, .01, -.03, .335, 8, 42, .62, 48]], pin=dict(l1=(.066, -.02, .311), l2=(.066, -.02, .332), post=(.062, .022, .285))),
    e_swap=dict(sec=6.6, act=a_swap, cam=[[0, 0, 0, .34, -30, 44, 1.08, 45], [.35, 0, 0, .43, -24, 36, 1.24, 45], [1, 0, 0, .42, -12, 28, 1.20, 45]], pin=dict(top=(.0, -.097, .332 + .27), imu=(.0, -.021, .319 + .17), jet=(.058, -.06, .280 + .09), brd=(bp(100, 60, 2)[0], bp(100, 60, 2)[1], bp(100, 60, 2)[2] + .09))),
    e_mark=dict(sec=5.4, act=a_mark, cam=[[0, .02, -.02, .38, 14, 36, .76, 48], [.6, .02, -.02, .31, 6, 48, .60, 48], [1, .015, -.02, .30, 0, 55, .54, 48]], pin=dict(arr=(.045, 0, .334))),
    p_top=dict(sec=1, act=a_flat, cam=[[0, .012, 0, .27, -10, 64, .92, 45], [1, .012, 0, .27, -10, 64, .92, 45]], pin=dict(imu=(0, 0, .3255), jet=(.058, -.045, .280), led=bp(47.9, 18, 1), p12=bp(6, 50, 18), can=bp(156, 44, 9), usb=bp(104, 3, 3), v5=bp(68, 96, 9), gl=bp(60, -13, 0), gr=bp(75, 113, 0), box=eb(.4, 1, .5), l1=(-.04, -.075, .3125))),
    p_apart=dict(sec=1, act=a_apart, cam=[[0, 0, 0, .365, -24, 28, 1.18, 46], [1, 0, 0, .365, -24, 28, 1.18, 46]], pin=dict(top=(.0, -.097, .332 + .235), imu=(.0, -.021, .319 + .15), jet=(.058, -.06, .280 + .075), post=(.062, .022, .29 + .075), brd=(bp(100, 60, 2)[0], bp(100, 60, 2)[1], bp(100, 60, 2)[2] + .085), box=eb(.3, 1, .3))))
def curve(K, u):
    K = np.array(K, float); i = int(np.clip(np.searchsorted(K[:, 0], u) - 1, 0, len(K) - 2)); f = ease((u - K[i, 0]) / (K[i + 1, 0] - K[i, 0])) if len(K) == 2 else (u - K[i, 0]) / (K[i + 1, 0] - K[i, 0]); x = K[:, 0]; Y = K[:, 1:]
    if len(K) == 2: return Y[0] * (1 - f) + Y[1] * f
    d = np.diff(Y, axis=0) / np.diff(x)[:, None]; m = np.vstack([d[0] * 0, (d[:-1] + d[1:]) / 2, d[-1] * 0]); h = x[i + 1] - x[i]; return (2 * f ** 3 - 3 * f ** 2 + 1) * Y[i] + (f ** 3 - 2 * f ** 2 + f) * h * m[i] + (3 * f ** 2 - 2 * f ** 3) * Y[i + 1] + (f ** 3 - f ** 2) * h * m[i + 1]
for nm in NAMES:
    sh = SH[nm]; D = os.path.join(OUT, nm); os.makedirs(D, exist_ok=True); nf = int(round(sh["sec"] * FPS)); K = []; fr = [0] if nm[0] == "p" else [int(nf * v) for v in (.08, .5, .95)] if "--peek" in A else range(0, nf, int(opt("--step", 1)))
    for k in G: show(k, True); shift(k, (0, 0, 0))
    for i in range(nf):
        u = i / (nf - 1); c = [float(v) for v in curve(sh["cam"], u)]; at = Vector(c[:3]); az, el = math.radians(c[3]), math.radians(c[4]); e = at + c[5] * Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))); q = (at - e).to_track_quat("-Z", "Y"); m = q.to_matrix(); K.append(dict(t=i / FPS, e=list(e), R=[list(m.col[0]), list(-m.col[1]), list(-m.col[2])], f=c[6] / 36 * W_))
        fn = os.path.join(D, "%04d.jpg" % i)
        if i not in fr or (os.path.exists(fn) and "--peek" not in A): continue
        cam.location = e; cam.rotation_euler = q.to_euler(); cd.lens = c[6]; cd.dof.focus_distance = c[5]; cd.dof.aperture_fstop = 8.; sh["act"](i / FPS, sh["sec"]); R.filepath = fn; bpy.ops.render.render(write_still=True)
        if i % 60 == 0: print("##", nm, i, nf, "%.0f 秒" % (time.time() - t0), flush=True)
    json.dump(dict(cam=K, pin=sh.get("pin", {}), sec=sh["sec"]), open(os.path.join(D, "cam.json"), "w")); print("## 完成", nm, "%.0f 秒" % (time.time() - t0), flush=True)
