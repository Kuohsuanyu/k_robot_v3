# Isaac Sim RTX 光達（Livox Mid-360 參數）放進室內場景網格（自備 room_physx.ply、route.npy，資料夾用環境變數 K1_LIDAR_DATA 指定）：在走道 8 個位置各收一幀，存命中點並算圖
# 參數來自官方教學 isaacsim_sensors_rtx_lidar_livox_mid360；掃描軌跡用 MuJoCo-LiDAR 套件的 Mid-360 資料（先跑（MuJoCo 環境） 的 pattern.py）
# python lidar.py [位置數]   → rtx_lidar.npz，之後（MuJoCo 環境） 跑 lidar_check.py
import os, sys, math, time; os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"; os.environ["GIT_PYTHON_REFRESH"] = "quiet"; sys.stdout.reconfigure(encoding="utf-8", errors="replace"); NP = int(sys.argv[1]) if len(sys.argv) > 1 else 8; sys.argv = sys.argv[:1]; T0 = time.time()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "width": 1280, "height": 720, "enable_motion_bvh": True, "extra_args": ["--/rtx/hydra/supportMultiTickRate=true", "--/rtx/rendering/perSensorTickTlas=true", "--/app/asyncRendering=false", "--/app/player/useFixedTimeStepping=true", "--/app/sensors/nv/lidar/enableRtxReflectanceInformation=true"]})
import numpy as np, trimesh, omni.usd, omni.timeline
from pxr import Usd, UsdGeom, UsdLux, UsdShade, Sdf, Gf, Vt
from isaacsim.core.utils.extensions import enable_extension
enable_extension("isaacsim.sensors.experimental.rtx"); enable_extension("isaacsim.core.simulation_manager"); app.update()
from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor, parse_generic_model_output_data
from isaacsim.core.simulation_manager import SimulationManager as SM
H = os.path.dirname(os.path.abspath(__file__)); O = os.environ.get("K1_LIDAR_DATA", "lidar_data"); Z = np.load(os.path.join(H, "mid360.npz")); AZ, EL = Z["az"], Z["el"]; S, M = AZ.shape; print("軌跡 %d 組 × %d 點" % (S, M), flush=True)
omni.usd.get_context().new_stage(); app.update(); st = omni.usd.get_context().get_stage(); UsdGeom.SetStageUpAxis(st, "Z"); UsdGeom.SetStageMetersPerUnit(st, 1.); UsdGeom.Xform.Define(st, "/World"); SM.setup_simulation(dt=1 / 60)
m = trimesh.load(os.path.join(O, "room_physx.ply"), force="mesh"); V, F = np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32); g = UsdGeom.Mesh.Define(st, "/World/room"); g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(V)); g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(F.ravel())); g.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(F), 3, np.int32))); g.CreateSubdivisionSchemeAttr("none"); g.CreateDoubleSidedAttr(True)
mt = UsdShade.Material.Define(st, "/World/m"); s = UsdShade.Shader.Define(st, "/World/m/s"); s.CreateIdAttr("UsdPreviewSurface"); s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.7, .7, .7)); s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.9); mt.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface"); UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mt); UsdLux.DomeLight.Define(st, "/World/Dome").CreateIntensityAttr(800)
P = np.load(os.path.join(O, "route.npy")); K = np.linspace(0, len(P) - 1, NP).astype(int); pose = []
for k in K: n = P[min(k + 10, len(P) - 1)] - P[max(k - 10, 0)]; y = math.atan2(n[1], n[0]); pose.append((P[k][0] + .09 * math.cos(y), P[k][1] + .09 * math.sin(y), .694 + .417, y))
C = "omni:sensor:Core:"; ns = np.arange(M) * int(1e8 / M)
at = {C + k: v for k, v in dict(scanType="SOLID_STATE", rayType="IDEALIZED", rotationDirection="CCW", scanRateBaseHz=10, patternFiringRateHz=10, numberOfEmitters=M, numberOfChannels=M, maxReturns=1, rangeCount=1, stateResolutionStep=1, nearRangeM=.1, farRangeM=70., waveLengthNm=905., rangeAccuracyM=0., azimuthErrorStd=0., elevationErrorStd=0., elementsCoordsType="CARTESIAN", rangeResolutionM=0., minReflectance=.01, minReflectionRangeM=70., outputFrameOfReference="SENSOR", outputMotionCompensationState="NONCOMPENSATED", skipDroppingInvalidPoints=True).items()}
li = Lidar.create("/World/Mid360", tick_rate=10, aux_output_level="BASIC", accumulate_outputs=True, schemas=["OmniSensorGenericLidarCoreEmitterStateAPI:s%03d" % (i + 1) for i in range(S)], attributes=at); pr = st.GetPrimAtPath("/World/Mid360")
for i in range(S):      # 每組掃描角度直接寫入 USD 陣列（交給 create() 會逐一展開成參數而失敗）
    b = C + "emitterState:s%03d:" % (i + 1)
    for k, v in dict(azimuthDeg=Vt.FloatArray.FromNumpy(-AZ[i]), elevationDeg=Vt.FloatArray.FromNumpy(EL[i]), fireTimeNs=Vt.UIntArray.FromNumpy(ns.astype(np.uint32)), channelId=Vt.UIntArray.FromNumpy(np.arange(1, M + 1, dtype=np.uint32)), rangeId=Vt.UIntArray.FromNumpy(np.zeros(M, np.uint32))).items():
        q = pr.GetAttribute(b + k); assert q, b + k
        if not i: print(k, q.GetTypeName())
        q.Set(v)
pass; pr.GetAttribute(C + "rangesMinM").Set([.1]); pr.GetAttribute(C + "rangesMaxM").Set([70.]); se = LidarSensor(li, annotators=["generic-model-output"]); print("光達建立 %.0f s" % (time.time() - T0), flush=True)
tl = omni.timeline.get_timeline_interface(); tl.play(); app.update(); Hh, Oo, last = [], [], None
def grab():
    d = se.get_data("generic-model-output"); d = d[0] if isinstance(d, tuple) else d
    if d is None: return None
    q = parse_generic_model_output_data(d); n = int(q.numElements)
    return None if n < M * .2 else (int(np.asarray(q.timestampNs).ravel()[0]), np.c_[np.asarray(q.x)[:n], np.asarray(q.y)[:n], np.asarray(q.z)[:n]])
for j, (x, y, z, w) in enumerate(pose):
    li.set_world_poses(positions=np.array([[x, y, z]], np.float32), orientations=np.array([[math.cos(w / 2), 0, 0, math.sin(w / 2)]], np.float32)); seen = 0; r = None
    for u in range(120):      # 換位置後丟掉前兩幀（可能橫跨移動瞬間），取第三幀
        app.update(); q = grab()
        if q and q[0] != last:
            last = q[0]; seen += 1
            if seen == 4: r = q[1]; break
    if r is None: print("位置", j, "沒收到資料", flush=True); continue
    e = np.linalg.norm(r, axis=1); r = r[(e > .1) & (e < 69) & np.isfinite(e)]; c, n = math.cos(w), math.sin(w); h = r @ np.array([[c, n, 0], [-n, c, 0], [0, 0, 1]]) + [x, y, z]; Hh.append(h); Oo.append([x, y, z]); print("位置 %d 命中 %d／%d，更新 %d 次" % (j, len(h), M, u + 1), flush=True)
np.savez_compressed(os.path.join(O, "rtx_lidar.npz"), h=np.concatenate(Hh), n=[len(h) for h in Hh], o=np.array(Oo)); print("完成 %.0f s" % (time.time() - T0), flush=True); os._exit(0)
