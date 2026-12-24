# Blender 執行：照分鏡檔算圖，每格另存鏡頭資料給後製對位
#   blender -b --factory-startup -P film2.py -- <分鏡.json> <鏡頭名稱,…> <輸出資料夾> [--res 1920x1080] [--spp 24] [--step 1] [--peek]
# 分鏡：{名稱: {rec, sec, t:[[u,時間],…], cam:[[u,方位角,距離,高,焦距,看的高度],…], follow, eng, exp, sun}}；方位角相對行進方向
import bpy, sys, os, re, json, math, time, pickle
import numpy as np
from mathutils import Vector, Quaternion, Matrix
A = sys.argv[sys.argv.index("--") + 1:]; opt = lambda k, d: A[A.index(k) + 1] if k in A else d
SH = json.load(open(A[0], encoding="utf-8")); NAMES = A[1].split(","); OUT = A[2]; H = os.path.dirname(os.path.abspath(__file__)); MOD = os.path.join(H, "..", "model"); SRC = os.environ.get("K1_SCENES", "scenes_data"); REC = os.path.join(SRC, "rec"); t0 = time.time(); say = lambda *a: print("##", *a, "｜%.0f 秒" % (time.time() - t0), flush=True)
RM = dict(graphite=(.45, 0), motor=(.35, .6), white=(.3, 0), accent=(.35, 0), green=(.5, 0), alu=(.32, .95), steel=(.3, 1), tube=(.3, .1), rubber=(.85, 0)); W_, H_ = [int(v) for v in opt("--res", "1920x1080").split("x")]


def shader(name, base, rough=.4, metal=0., em=None, es=0.):
    m = bpy.data.materials.new(name); m.use_nodes = True; p = m.node_tree.nodes["Principled BSDF"]; p.inputs["Base Color"].default_value = (*base, 1); p.inputs["Roughness"].default_value = rough; p.inputs["Metallic"].default_value = metal
    if em: p.inputs["Emission Color"].default_value = (*em, 1); p.inputs["Emission Strength"].default_value = es
    return m
def gridmat(name, base, line, es, cell=.5, w=.010, rough=.32):      # 世界座標格線（發光細線）
    m = shader(name, base, rough); N, L = m.node_tree.nodes, m.node_tree.links; p = N["Principled BSDF"]; g = N.new("ShaderNodeNewGeometry"); s = N.new("ShaderNodeSeparateXYZ"); L.new(g.outputs["Position"], s.inputs[0]); o = []
    for k in (0, 1):
        a = N.new("ShaderNodeMath"); a.operation = "PINGPONG"; a.inputs[1].default_value = cell / 2; L.new(s.outputs[k], a.inputs[0]); b = N.new("ShaderNodeMath"); b.operation = "LESS_THAN"; b.inputs[1].default_value = w / 2; L.new(a.outputs[0], b.inputs[0]); o.append(b)
    c = N.new("ShaderNodeMath"); c.operation = "MAXIMUM"; L.new(o[0].outputs[0], c.inputs[0]); L.new(o[1].outputs[0], c.inputs[1]); d = N.new("ShaderNodeMath"); d.operation = "MULTIPLY"; d.inputs[1].default_value = es; L.new(c.outputs[0], d.inputs[0]); p.inputs["Emission Color"].default_value = (*line, 1); L.new(d.outputs[0], p.inputs["Emission Strength"]); return m
def mesh(nm, V, F, mat, smooth=False):
    me = bpy.data.meshes.new(nm); me.from_pydata([tuple(v) for v in V], [], [tuple(int(i) for i in f) for f in F]); me.materials.append(mat); smooth and me.shade_smooth(); o = bpy.data.objects.new(nm, me); bpy.context.scene.collection.objects.link(o); return o
CB = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float); CF = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]; CE = [(4, 5), (5, 6), (6, 7), (7, 4)]
def blocks(g, off, M, edges=True):
    V, F, E = [], [], []
    for b in g["boxes"]:
        p, R, s = b[:3], b[3:12].reshape(3, 3), b[12:]; P = (CB * s) @ R.T + p + off; n = len(V) * 8; V.append(P); F += [[i + n for i in f] for f in CF]; E += [(P[a], P[c]) for a, c in CE]
    if V: mesh("blk", np.concatenate(V), F, M["blk"])
    for c in g["cyls"]:
        p, R, s = c[:3], c[3:12].reshape(3, 3), c[12:]; bpy.ops.mesh.primitive_cylinder_add(radius=s[0], depth=2 * s[1], vertices=48); o = bpy.context.object; o.matrix_world = Matrix.Translation(Vector(p + off)) @ Matrix(R.tolist()).to_4x4(); o.data.materials.append(M["acc"]); o.data.shade_smooth()
    if len(g["hv"]): mesh("hf", g["hv"] + off + [0, 0, .002], g["hf"], M["hf"], True)
    if edges and E:
        cu = bpy.data.curves.new("edge", "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = .006; cu.materials.append(M["edge"])
        for a, b in E: s = cu.splines.new("POLY"); s.points.add(1); s.points[0].co = (*a, 1); s.points[1].co = (*b, 1)
        bpy.context.scene.collection.objects.link(bpy.data.objects.new("edge", cu))


class Stage:      # 一個場景只建一次，多個鏡頭共用
    def __init__(s, sh):
        q = np.load(os.path.join(REC, sh["rec"] + ".npz")); s.scn = str(q["scene"]); s.lab = s.scn in ("lab", "arena"); PH = os.path.basename(s.scn.replace("\\", "/"))[:-4] if "polyhaven" in s.scn else ""
        if s.lab: bpy.ops.wm.read_factory_settings(use_empty=True)
        else: bpy.ops.wm.open_mainfile(filepath=os.path.join(REC, PH + ".blend" if PH else "bistro.blend" if "bistro" in s.scn else "apt0.blend"))
        if not s.lab and not PH and "bistro" not in s.scn:      # 公寓的樓梯、扶手是 0.1 mm 厚的雙面薄片，兩面互相打架會出現黑塊 → 只留一面（只改記憶體裡的，不改檔案）
            import bmesh
            for o in [o for o in bpy.data.objects if o.type == "MESH" and "stair" in o.name]:
                b = bmesh.new(); b.from_mesh(o.data); sc = o.matrix_world.to_scale()[0]; n0 = len(b.faces); bmesh.ops.remove_doubles(b, verts=b.verts, dist=.0003 / sc); K = {}; d = []
                for f in b.faces: k = frozenset(v.index for v in f.verts); d.append(f) if k in K else K.setdefault(k, 1)
                bmesh.ops.delete(b, geom=d, context="FACES_ONLY"); bmesh.ops.recalc_face_normals(b, faces=b.faces); b.to_mesh(o.data); n1 = len(b.faces); b.free(); o.data.shade_flat(); say("去掉重疊面", n0, "→", n1)
        if "bistro" in s.scn:      # 整條街太大：只留路線附近的物件，貼圖限 2K，每格同步才快
            c0 = np.array(q["p"][(q["t"] >= sh["t"][0][1]) & (q["t"] <= sh["t"][-1][1]), 0, :2]).mean(0); n = 0
            for o in list(bpy.data.objects):
                if o.type != "MESH": continue
                B = [o.matrix_world @ Vector(v) for v in o.bound_box]; lo, hi = np.min(B, 0)[:2], np.max(B, 0)[:2]; dd = np.linalg.norm(np.maximum(0, np.maximum(lo - c0, c0 - hi)))
                if dd > 70 or (dd > 28 and max(o.dimensions) < 1.5): bpy.data.objects.remove(o); n += 1
            bpy.context.scene.render.use_simplify = True; bpy.context.scene.cycles.texture_limit_render = "2048"; say("移除遠處物件", n, "剩", len(bpy.data.objects))
        S = s.S = bpy.context.scene; w = bpy.data.worlds.new("w"); S.world = w; w.use_nodes = True; N, L = w.node_tree.nodes, w.node_tree.links; add = S.collection.objects.link
        def area(loc, rot, size, e, col=(1, 1, 1), sy=None):
            l = bpy.data.lights.new("a", "AREA"); l.energy = e; l.size = size; l.color = col
            if sy: l.shape = "RECTANGLE"; l.size_y = sy
            o = bpy.data.objects.new("a", l); o.location = loc; o.rotation_euler = rot; add(o); return o
        if s.lab:
            N["Background"].inputs[0].default_value = (.010, .014, .022, 1); N["Background"].inputs[1].default_value = 1.; M = dict(blk=gridmat("blk", (.034, .040, .052), (.12, .5, 1.), .45, .25, .006, .38), acc=shader("acc", (.5, .16, .03), .35, .2), hf=gridmat("hf", (.050, .056, .070), (.15, .6, 1.), .6, .25, .007, .55), edge=shader("edge", (0, 0, 0), 1, 0, (.10, .62, 1.), 5.))
            fl = gridmat("floor", (.018, .021, .028), (.10, .45, .9), .55, 1., .012, .22); z = 0.
            if s.scn == "lab": blocks({k: q[k] for k in ("boxes", "cyls", "hv", "hf")}, np.zeros(3), M); mesh("floor", [[-60, -60, z - .001], [60, -60, z - .001], [60, 60, z - .001], [-60, 60, z - .001]], [[0, 1, 2, 3]], fl); s.L = [area((0, 0, 6.5), (0, 0, 0), 3.5, 330, (.92, .96, 1.)), area((0, 4.5, 3.2), (math.radians(-65), 0, 0), 3, 420, (.35, .65, 1.), 1.), area((0, -4.5, 2.6), (math.radians(65), 0, 0), 3, 420, (1., .80, .60), 1.)]; [setattr(o, 'visible_glossy', False) for o in s.L[:1]]
            else:
                G = pickle.load(open(os.path.join(REC, "lab_arena_geo.pkl"), "rb")); s.DX, s.DY = 12.5, 5.6; [blocks(g, np.array([g["k"] * s.DX, g["i"] * s.DY, 0.]), M, True) for g in G]; mesh("floor", [[-60, -60, -.012], [110, -60, -.012], [110, 130, -.012], [-60, 130, -.012]], [[0, 1, 2, 3]], fl); s.L = []; [area((x, y, 14), (0, 0, 0), 14, 3000, (.85, .93, 1.)) for x in (0, 20, 40) for y in (5, 28, 52)]; l = bpy.data.lights.new("sun", "SUN"); l.energy = 1.2; l.angle = .2; l.color = (.7, .85, 1.); o = bpy.data.objects.new("sun", l); o.rotation_euler = (.7, .3, 0); add(o)
        else:
            N.clear(); e = N.new("ShaderNodeTexEnvironment"); e.image = bpy.data.images.load(os.path.join(SRC, "polyhaven", "puresky_2k.hdr") if PH else os.path.join(SRC, "bistro", "Bistro_v5_2", "san_giuseppe_bridge_4k.hdr")); bg = N.new("ShaderNodeBackground"); bg.inputs[1].default_value = sh.get("sky", 1.); o = N.new("ShaderNodeOutputWorld"); L.new(e.outputs[0], bg.inputs[0]); L.new(bg.outputs[0], o.inputs[0]); s.L = []
            if "bistro" in s.scn or PH: l = bpy.data.lights.new("sun", "SUN"); l.energy = 3.5; l.angle = .01; l.color = (1, .93, .82); so = bpy.data.objects.new("sun", l); so.rotation_euler = (math.radians(sh.get("elev", 42)), 0, math.radians(sh.get("sun", 60))); add(so)
            else: [area((x, y, 2.75), (0, 0, 0), 2.2, 90) for x, y in ((1, -2), (1, -5.5), (2.8, 2))]
        s.key = (s.scn, sh["rec"]) if s.lab else s.scn; s.ME = {}; s.robot_parts(str(q["robot"]), float(q["rw"])); s.EM = []; cd = bpy.data.cameras.new("c"); s.cam = bpy.data.objects.new("c", cd); add(s.cam); S.camera = s.cam; cd.clip_start = .05; cd.clip_end = 400
        R = S.render; R.resolution_x, R.resolution_y, R.resolution_percentage = W_, H_, 100; S.view_settings.view_transform = "AgX"; R.threads_mode = "FIXED"; R.threads = int(opt("--th", 5)); R.image_settings.file_format = "JPEG"; R.image_settings.quality = 95; R.engine = "CYCLES"; C = S.cycles; C.samples = int(opt("--spp", 24)); C.use_denoising = True; C.denoiser = "OPTIX"; C.device = "GPU"; C.max_bounces = 5; C.use_adaptive_sampling = True; R.use_persistent_data = True; pr = bpy.context.preferences.addons["cycles"].preferences; pr.compute_device_type = "OPTIX"; pr.get_devices(); [setattr(d, "use", d.type == "OPTIX") for d in pr.devices]
    def robot_parts(s, rb, rw):      # 網格只讀一次，多台共用
        cur = None; MT = {}; s.parts = []
        for l in open(os.path.join(MOD, rb), encoding="utf-8").read().split("\n"):
            b = re.search(r'<body name="([^"]+)"', l); cur = b.group(1) if b else cur; g = re.search(r'class="visual" mesh="([^"]+)" rgba="([^"]+)"', l)
            if not g: continue
            nm = g.group(1); k = nm.split("_")[-1]; bpy.ops.wm.stl_import(filepath=os.path.join(MOD, "meshes", nm + ".stl")); ob = bpy.context.object; ps = re.search(r' pos="([^"]+)"', l); loc = [float(v) for v in ps.group(1).split()] if ps else (0, 0, 0); c = rw / .2945 if "wheel" in nm and k == "rubber" else 1.
            if k not in MT: MT[k] = shader("K1_" + k, [float(v) ** 2.2 for v in g.group(2).split()[:3]], *RM.get(k, (.4, 0)))
            ob.data.materials.clear(); ob.data.materials.append(MT[k]); ob.data.shade_auto_smooth(angle=math.radians(35)) if hasattr(ob.data, "shade_auto_smooth") else None; md = [(m.type, m) for m in ob.modifiers]; s.parts.append((cur, ob.data, loc, (c, 1, c), ob)); ob.hide_render = True
    def bots(s, n, names):
        for o in s.EM: [bpy.data.objects.remove(c) for c in list(o["e"].children)] if False else None
        while len(s.EM) < n:
            E = {}
            for nm in names: e = bpy.data.objects.new("e", None); e.rotation_mode = "QUATERNION"; s.S.collection.objects.link(e); E[nm] = e
            for cur, me, loc, sc, src in s.parts: o = src.copy(); o.hide_render = False; s.S.collection.objects.link(o); o.parent = E[cur]; o.location, o.scale, o.rotation_euler = loc, sc, (0, 0, 0)
            s.EM.append(E)
        for i, E in enumerate(s.EM):
            for e in E.values():
                for c in e.children: c.hide_render = i >= n
    def scan(s, P, k):      # 前方地形取樣點：小圓片，依高低上色（低＝藍、高＝橘）；k＝0～1 展開
        if not hasattr(s, "sc"):
            a = np.arange(8) * math.pi / 4; s.disc = np.c_[np.cos(a), np.sin(a), 0 * a]; s.sm = []
            for j in range(5): f = j / 4; c = np.array([.04, .55, 1.]) * (1 - f) + np.array([1., .36, .03]) * f; s.sm.append(shader("dot%d" % j, (0, 0, 0), 1, 0, tuple(c), 14.))
            me = bpy.data.meshes.new("dots"); n = len(P); me.from_pydata([(0, 0, -9)] * (8 * n), [], [tuple(range(8 * i, 8 * i + 8)) for i in range(n)]); [me.materials.append(m) for m in s.sm]; s.sc = bpy.data.objects.new("dots", me); s.S.collection.objects.link(s.sc); s.sc.visible_shadow = False
        me = s.sc.data; s.sc.hide_render = k <= 0
        if k <= 0: return
        o = np.lexsort((P[:, 1], P[:, 0])); d = np.hypot(*(P[:, :2] - P[:, :2].mean(0)).T); r = .019 * np.clip(3 * k - 2 * d / d.max(), 0, 1); V = (s.disc[None] * r[:, None, None] + P[:, None] + [0, 0, .012]).reshape(-1, 3); me.vertices.foreach_set("co", V.astype(np.float32).ravel()); z = P[:, 2] - np.percentile(P[:, 2], 10); me.polygons.foreach_set("material_index", np.clip(z / .22 * 4, 0, 4).round().astype(np.int32)); me.update()
    def pose(s, i, names, T, P, Q, t, off=(0, 0, 0)):
        j = int(np.clip(np.searchsorted(T, t) - 1, 0, len(T) - 2)); f = float(np.clip((t - T[j]) / (T[j + 1] - T[j]), 0, 1))
        for k, n in enumerate(names): s.EM[i][n].location = Vector(P[j, k] * (1 - f) + P[j + 1, k] * f + off); s.EM[i][n].rotation_quaternion = Quaternion(Q[j, k].tolist()).slerp(Quaternion(Q[j + 1, k].tolist()), f)


def curve(K, u):      # 關鍵格間平滑內插（單調三次）
    K = np.array(K, float)
    if len(K) == 1: return K[0, 1:]
    from numpy import interp; x = K[:, 0]; Y = K[:, 1:]; i = int(np.clip(np.searchsorted(x, u) - 1, 0, len(x) - 2)); h = x[i + 1] - x[i]; f = np.clip((u - x[i]) / h, 0, 1); d = np.diff(Y, axis=0) / np.diff(x)[:, None]; m = np.vstack([d[:1] * 0 + d[0], np.where(d[:-1] * d[1:] > 0, 2 * d[:-1] * d[1:] / np.where(d[:-1] + d[1:] == 0, 1, d[:-1] + d[1:]), 0), d[-1:]]) if len(d) > 1 else np.vstack([d[0], d[0]]); a, b = Y[i], Y[i + 1]
    return (2 * f ** 3 - 3 * f ** 2 + 1) * a + (f ** 3 - 2 * f ** 2 + f) * h * m[i] + (-2 * f ** 3 + 3 * f ** 2) * b + (f ** 3 - f ** 2) * h * m[i + 1]


cur = None
for nm in NAMES:
    sh = SH[nm]; q = np.load(os.path.join(REC, sh["rec"] + ".npz")); scn = str(q["scene"]); names = [str(x) for x in q["names"]]; T = q["t"]; T = T - T[0] if scn == "arena" else T
    k = (scn, sh["rec"]) if scn == "lab" else scn
    if cur is None or cur.key != (k if scn != "arena" else (scn, cur.key[1])): cur = Stage(sh); say("場景", scn)
    S = cur.S; S.view_settings.exposure = sh.get("exp", 0.); D = os.path.join(OUT, nm); os.makedirs(D, exist_ok=True); n = int(round(sh["sec"] * 30)); C = []; K = []; ar = scn == "arena"
    if ar: P, Q, ij = q["P"], q["Q"], q["ij"]; cur.bots(len(P), names)
    else: P, Q = q["p"], q["q"]; cur.bots(1, names); w = 75; pad = np.pad(P[:, 0], ((w // 2, w // 2), (0, 0)), "edge"); sm = np.c_[[np.convolve(pad[:, i], np.ones(w) / w, "valid") for i in range(3)]].T; d = sm[min(len(sm) - 1, int(np.searchsorted(T, sh["t"][-1][1])))] - sm[int(np.searchsorted(T, sh["t"][0][1]))]; hd = math.radians(sh["head"]) if "head" in sh else math.atan2(d[1], d[0])
    fr = range(0, n, int(opt("--step", 1))) if "--peek" not in A else [int(n * v) for v in (.05, .5, .95)]
    for i in range(n):
        u = i / max(1, n - 1); t = float(curve(sh["t"], u)[0]); c = curve(sh["cam"], u)
        if ar: at = Vector((c[0], c[1], c[2])); a = math.radians(c[3]); e = at + Vector((c[4] * math.cos(a), c[4] * math.sin(a), c[5])); f = c[6]
        else:
            b = np.array([np.interp(t, T, sm[:, j]) for j in range(3)]); fx = sh.get("fix"); b = np.array(fx) if fx else b; az, ds, hh, f, lk = c[:5]; a = hd + math.radians(az); g = b[2] - .69; at = Vector((b[0], b[1], g + lk)); e = Vector((b[0] + ds * math.cos(a), b[1] + ds * math.sin(a), g + hh))
        r = (at - e).to_track_quat("-Z", "Y"); m = r.to_matrix(); K.append(dict(t=t, e=list(e), R=[list(m.col[0]), list(-m.col[1]), list(-m.col[2])], f=f / 36. * W_))
        fn = os.path.join(D, "%04d.jpg" % i)
        if i not in fr or (os.path.exists(fn) and "--peek" not in A): continue
        cur.cam.location = e; cur.cam.rotation_euler = r.to_euler(); cur.cam.data.lens = f
        if ar: [cur.pose(j, names, T, P[j], Q[j], t, (ij[j, 1] * cur.DX, ij[j, 0] * cur.DY, 0)) for j in range(len(P))]
        else:
            cur.pose(0, names, T, P, Q, t); sk = sh.get("scan")
            if sk:
                if "hs" in q.files: hs = HS if (HS := globals().get("HS_" + nm)) is not None else globals().setdefault("HS_" + nm, q["hs"]); G = hs[min(len(hs) - 1, int(np.searchsorted(T, t)))]
                else:
                    hf = globals().get("HF_" + nm) or globals().setdefault("HF_" + nm, (lambda z: (z["z"], z["lo"]))(np.load(os.path.join(SRC, "hf", sh["hf"] + ".npz")))); j = int(np.searchsorted(T, t)); j = min(j, len(P) - 1); w_, x_, y_, z_ = Q[j, 0]; yw = math.atan2(2 * (w_ * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_)); gx, gy = np.meshgrid(np.linspace(-.6, .6, 13) + .3, np.linspace(-.4, .4, 9)); gx, gy = gx.ravel(), gy.ravel(); X = P[j, 0, 0] + math.cos(yw) * gx - math.sin(yw) * gy; Y = P[j, 0, 1] + math.sin(yw) * gx + math.cos(yw) * gy; Z, lo = hf; G = np.c_[X, Y, Z[np.clip(((Y - lo[1]) / .025).astype(int), 0, Z.shape[0] - 1), np.clip(((X - lo[0]) / .025).astype(int), 0, Z.shape[1] - 1)] + .015]
                ts = u * sh["sec"]; cur.scan(G, min(1., max(0., (ts - sk[0]) / .7)) * min(1., max(0., (sk[1] - ts) / .3)))
            elif hasattr(cur, "sc"): cur.sc.hide_render = True
            for l, o in zip(cur.L, ((0, 0, 6.5), (0, 4.5, 3.2), (0, -4.5, 2.6))): l.location = (b[0] + o[0], b[1] + o[1], g + o[2])
        S.render.filepath = fn; bpy.ops.render.render(write_still=True)
        if i % 60 == 0: say(nm, i, "/", n)
    json.dump(K, open(os.path.join(D, "cam.json"), "w")); say("完成", nm, n, "格")
