# Blender 執行：公開場域＋K1 真實模擬動作 → 畫面
#   blender -b --factory-startup -P film.py -- <動作.npz> <輸出前綴> [--t 1.5,4] [--anim 起,迄] [--cam side|front|chase|low] [--res 1280x720] [--eng cycles|eevee] [--spp 48] [--th 4] [--dev cpu|gpu]
import bpy, sys, os, re, math, time
import numpy as np
from mathutils import Vector, Quaternion, Matrix
A = sys.argv[sys.argv.index("--") + 1:]; opt = lambda k, d: A[A.index(k) + 1] if k in A else d
t0 = time.time(); H = os.path.dirname(os.path.abspath(__file__)); MOD = os.path.join(H, "..", "model"); SRC = os.environ.get("K1_SCENES", "scenes_data"); q = np.load(A[0]); scn = str(q["scene"]); P, Q, T = q["p"], q["q"], q["t"]; say = lambda *a: print("##", *a, "｜%.0f 秒" % (time.time() - t0), flush=True)
# ---------- 場域（第一次匯入後存成 .blend） ----------
PH = os.path.basename(scn.replace("\\", "/"))[:-4] if "polyhaven" in scn else ""; BL = os.path.join(SRC, "rec", PH + ".blend" if PH else "bistro.blend" if "bistro" in scn else "apt0.blend")
if os.path.exists(BL): bpy.ops.wm.open_mainfile(filepath=BL)
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if "bistro" in scn:
        bpy.ops.import_scene.fbx(filepath=os.path.join(SRC, "bistro", "Bistro_v5_2", "BistroExterior.fbx"), use_anim=False)
        for m in bpy.data.materials:      # 貼圖的 Specular 是打包圖（R 遮蔽、G 粗糙、B 金屬），接回對的位置
            if not m.node_tree: continue
            N, L = m.node_tree.nodes, m.node_tree.links; b = next((n for n in N if n.type == "BSDF_PRINCIPLED"), None)
            if not b: continue
            for n in [n for n in N if n.type == "TEX_IMAGE" and n.image and "_Specular" in n.image.name]:
                for l in [l for l in L if l.from_node == n]: L.remove(l)
                n.image.colorspace_settings.name = "Non-Color"; s = N.new("ShaderNodeSeparateColor"); L.new(n.outputs["Color"], s.inputs[0]); L.new(s.outputs[1], b.inputs["Roughness"]); L.new(s.outputs[2], b.inputs["Metallic"])
            for k in ("Specular IOR Level",):
                for l in [l for l in L if l.to_node == b and l.to_socket.name == k]: L.remove(l)
                b.inputs[k].default_value = .5
    elif PH: bpy.ops.import_scene.gltf(filepath=os.path.join(SRC, "polyhaven", PH, PH + ".gltf"))
    else:
        import json; D = os.path.join(SRC, "replicacad"); j = json.load(open(os.path.join(D, "configs", "scenes", "apt_0.scene_instance.json"))); Y = Matrix.Rotation(math.pi / 2, 4, "X")
        def add(p, M):
            old = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=p)
            for o in set(bpy.data.objects) - old:
                if o.parent is None: o.matrix_world = M @ o.matrix_world
        add(os.path.join(D, j["stage_instance"]["template_name"] + ".glb"), Matrix())
        for o in j["object_instances"]:
            c = os.path.join(D, "configs", o["template_name"] + ".object_config.json"); p = os.path.join(D, o["template_name"] + ".glb"); com = Vector((0, 0, 0))
            if os.path.exists(c): g = json.load(open(c)); p = os.path.normpath(os.path.join(os.path.dirname(c), g.get("render_asset", p))); com = Vector(g.get("COM", [0, 0, 0]))
            if not os.path.exists(p): continue
            R = Quaternion(o["rotation"]).to_matrix(); t = Vector(o["translation"]); t = t - R @ com if o.get("translation_origin", "COM").upper() == "COM" else t; add(p, Y @ Matrix.Translation(t) @ R.to_4x4() @ Y.inverted())
    bpy.ops.wm.save_as_mainfile(filepath=BL)
say("場域", len(bpy.data.objects), "物件")
S = bpy.context.scene
# ---------- 天空與太陽 ----------
w = bpy.data.worlds.new("w"); S.world = w; w.use_nodes = True; N, L = w.node_tree.nodes, w.node_tree.links; N.clear(); e = N.new("ShaderNodeTexEnvironment"); e.image = bpy.data.images.load(os.path.join(SRC, "polyhaven", "puresky_2k.hdr") if PH else os.path.join(SRC, "bistro", "Bistro_v5_2", "san_giuseppe_bridge_4k.hdr")); bg = N.new("ShaderNodeBackground"); bg.inputs[1].default_value = float(opt("--sky", 1.)); o = N.new("ShaderNodeOutputWorld"); L.new(e.outputs[0], bg.inputs[0]); L.new(bg.outputs[0], o.inputs[0])
if "bistro" in scn or PH: s = bpy.data.lights.new("sun", "SUN"); s.energy = 3.5; s.angle = .01; s.color = (1, .93, .82); so = bpy.data.objects.new("sun", s); so.rotation_euler = (math.radians(42), 0, math.radians(float(opt("--sun", 60)))); S.collection.objects.link(so)
else:
    for x, y in ((1, -2), (1, -5.5), (2.8, 2)): s = bpy.data.lights.new("a", "AREA"); s.energy = 90; s.size = 2.2; so = bpy.data.objects.new("a", s); so.location = (x, y, 2.75); S.collection.objects.link(so)
# ---------- 機器人：依 MJCF 的外觀網格，位置直接用模擬結果 ----------
x = open(os.path.join(MOD, str(q["robot"])), encoding="utf-8").read(); names = [str(n) for n in q["names"]]; EM = {}
for n in names: EM[n] = bpy.data.objects.new("K1_" + n, None); EM[n].rotation_mode = "QUATERNION"; S.collection.objects.link(EM[n])
RM = dict(graphite=(.45, 0), motor=(.35, .6), white=(.3, 0), accent=(.35, 0), green=(.5, 0), alu=(.32, .95), steel=(.3, 1), tube=(.3, .1), rubber=(.85, 0)); cur = None; MT = {}
for l in x.split("\n"):
    b = re.search(r'<body name="([^"]+)"', l); cur = b.group(1) if b else cur
    g = re.search(r'class="visual" mesh="([^"]+)" rgba="([^"]+)"', l)
    if not g: continue
    nm = g.group(1); k = nm.split("_")[-1]; bpy.ops.wm.stl_import(filepath=os.path.join(MOD, "meshes", nm + ".stl")); ob = bpy.context.object; ob.parent = EM[cur]; ob.location = (0, 0, 0); ob.rotation_euler = (0, 0, 0)
    ps = re.search(r' pos="([^"]+)"', l)
    if ps: ob.location = [float(v) for v in ps.group(1).split()]
    if "wheel" in nm and k == "rubber": c = float(q["rw"]) / .2945; ob.scale = (c, 1, c)
    if k not in MT:
        m = bpy.data.materials.new("K1_" + k); m.use_nodes = True; p = m.node_tree.nodes["Principled BSDF"]; c = [float(v) for v in g.group(2).split()]; p.inputs["Base Color"].default_value = [v ** 2.2 for v in c[:3]] + [1]; p.inputs["Roughness"].default_value, p.inputs["Metallic"].default_value = RM.get(k, (.4, 0)); MT[k] = m
    ob.data.materials.clear(); ob.data.materials.append(MT[k]); ob.data.shade_auto_smooth(angle=math.radians(35)) if hasattr(ob.data, "shade_auto_smooth") else None
def pose(t):
    i = int(np.clip(np.searchsorted(T, t) - 1, 0, len(T) - 2)); f = float(np.clip((t - T[i]) / (T[i + 1] - T[i]), 0, 1))
    for j, n in enumerate(names): a, b = Quaternion(Q[i, j]), Quaternion(Q[i + 1, j]); EM[n].location = Vector(P[i, j] * (1 - f) + P[i + 1, j] * f); EM[n].rotation_quaternion = a.slerp(b, f)
# ---------- 鏡頭：跟著平滑後的機身位置 ----------
cd = bpy.data.cameras.new("c"); cam = bpy.data.objects.new("c", cd); S.collection.objects.link(cam); S.camera = cam; cd.clip_start = .05; cd.clip_end = 400; CAM = opt("--cam", "side"); K = np.ones(75) / 75; sm = np.c_[[np.convolve(np.pad(P[:, 0, i], 37, "edge"), K, "valid") for i in range(3)]].T; hd = np.arctan2(sm[-1, 1] - sm[0, 1], sm[-1, 0] - sm[0, 0])
CF = dict(side=(-80, 2.9, .75, 32), front=(28, 3.4, .55, 35), chase=(155, 3.2, 1.25, 28), low=(-48, 2.4, .22, 26))      # 相對行進方向的角度、距離、離地高、焦距
def camera(t):
    c = np.array([np.interp(t, T, sm[:, i]) for i in range(3)]); a, d, h, f = CF[CAM]; a = hd + math.radians(a); g = c[2] - .69; p = Vector((c[0] + d * math.cos(a), c[1] + d * math.sin(a), g + h)); cam.location = p; cam.rotation_euler = (Vector((c[0], c[1], g + .5)) - p).to_track_quat("-Z", "Y").to_euler(); cd.lens = f
# ---------- 算圖 ----------
W_, H_ = [int(v) for v in opt("--res", "1280x720").split("x")]; R = S.render; R.resolution_x, R.resolution_y, R.resolution_percentage = W_, H_, 100; S.view_settings.view_transform = "AgX"; S.view_settings.exposure = float(opt("--exp", 0.)); R.threads_mode = "FIXED"; R.threads = int(opt("--th", 4)); R.image_settings.file_format = "PNG"
if opt("--eng", "cycles") == "cycles":
    R.engine = "CYCLES"; S.cycles.samples = int(opt("--spp", 48)); S.cycles.use_denoising = True; S.cycles.device = "GPU" if opt("--dev", "cpu") == "gpu" else "CPU"; S.cycles.max_bounces = 6; R.use_persistent_data = True
    if opt("--dev", "cpu") == "gpu": pr = bpy.context.preferences.addons["cycles"].preferences; pr.compute_device_type = "OPTIX"; pr.get_devices(); [setattr(d, "use", d.type == "OPTIX") for d in pr.devices]
else: R.engine = "BLENDER_EEVEE"; S.eevee.taa_render_samples = int(opt("--spp", 32)); S.eevee.use_raytracing = True
out = A[1]; say("機器人", len(MT), "種材質")
if "--anim" in A:
    a, b = [float(v) for v in opt("--anim", "").split(",")]
    for i in range(int(round((b - a) * 30))):
        f = "%s_%04d.png" % (out, i)
        if os.path.exists(f): continue      # 中斷後可接著算
        pose(a + i / 30); camera(a + i / 30); R.filepath = f; bpy.ops.render.render(write_still=True)
        if i % 30 == 0: say("第", i, "格")
else:
    for t in opt("--t", "3").split(","): pose(float(t)); camera(float(t)); R.filepath = "%s_%s_%s.png" % (out, CAM, t); bpy.ops.render.render(write_still=True); say("完成", R.filepath)
