# Blender 執行：FBX/GLB 場域 → 三角網格 npz（公尺、z 朝上，含物件名與材質名）＋USD（給 Isaac Sim 出畫面）
#   blender -b --factory-startup -P fbx2npz.py -- <輸入> <輸出資料夾> <名稱> [縮放]
import bpy, sys, os, time
import numpy as np
from mathutils import Matrix
A = sys.argv[sys.argv.index("--") + 1:]; src, out, name = A[:3]; k = float(A[3]) if len(A) > 3 else 1.; t0 = time.time(); os.makedirs(out, exist_ok=True); bpy.ops.wm.read_factory_settings(use_empty=True)
if src.lower().endswith(".fbx"): bpy.ops.import_scene.fbx(filepath=src, use_anim=False)
else: bpy.ops.import_scene.gltf(filepath=src)
print("## 匯入", len(bpy.data.objects), "物件", round(time.time() - t0), "秒", flush=True); bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); V, F, O, M, ON, MN, n = [], [], [], [], [], {}, 0
for ob in bpy.data.objects:
    if ob.type != "MESH": continue
    e = ob.evaluated_get(dg); me = e.to_mesh(); me.calc_loop_triangles(); m = len(me.vertices); c = len(me.loop_triangles)
    if not c: e.to_mesh_clear(); continue
    v = np.empty(m * 3, np.float32); me.vertices.foreach_get("co", v); f = np.empty(c * 3, np.int32); me.loop_triangles.foreach_get("vertices", f); mi = np.empty(c, np.int32); me.loop_triangles.foreach_get("material_index", mi); W = np.array(ob.matrix_world); v = v.reshape(-1, 3) @ W[:3, :3].T + W[:3, 3]
    loc = np.array([MN.setdefault(s.material.name if s.material else "無", len(MN)) for s in ob.material_slots] or [MN.setdefault("無", len(MN))]); V.append((v * k).astype(np.float32)); F.append(f.reshape(-1, 3) + n); O.append(np.full(c, len(ON), np.int32)); M.append(loc[np.clip(mi, 0, len(loc) - 1)]); ON.append(ob.name); n += m; e.to_mesh_clear()
V, F = np.vstack(V), np.vstack(F); np.savez_compressed(os.path.join(out, name + ".npz"), v=V, f=F, o=np.concatenate(O), m=np.concatenate(M).astype(np.int32), on=np.array(ON), mn=np.array(list(MN)))
print("## 範圍", V.min(0).round(2), V.max(0).round(2), "面", len(F), "物件", len(ON), "材質", len(MN), round(time.time() - t0), "秒", flush=True)
if "--nousd" not in A:
    bpy.ops.wm.usd_export(filepath=os.path.join(out, name + ".usdc"), export_animation=False, export_materials=True, export_textures_mode="KEEP", relative_paths=True, export_lights=False, export_cameras=False); print("## USD", round(os.path.getsize(os.path.join(out, name + ".usdc")) / 1e6), "MB", round(time.time() - t0), "秒", flush=True)
