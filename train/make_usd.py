# k1_v7.xml → USD（PhysX／Isaac Lab 用）。質量、慣量、關節全部直接取自 MJCF 編譯結果，兩邊同一份資料。（Isaac Lab 環境）
import os, sys
import mujoco
from pxr import Gf, Usd, UsdGeom, UsdPhysics
H = os.path.dirname(os.path.abspath(__file__)); MOD = os.path.join(H, "..", "model")


def main(name):
    x = open(os.path.join(MOD, name + ".xml"), encoding="utf-8").read(); x = "\n".join(l for l in x.split("\n") if 'class="visual" mesh' not in l and "<mesh name" not in l)
    m = mujoco.MjModel.from_xml_string(x); d = mujoco.MjData(m); d.qpos[:] = 0; d.qpos[3] = 1; mujoco.mj_kinematics(m, d); nm = lambda t, i: mujoco.mj_id2name(m, t, i)
    os.makedirs(os.path.join(H, "usd"), exist_ok=True); f = os.path.join(H, "usd", name + ".usda"); st = Usd.Stage.CreateNew(f) if not os.path.exists(f) else Usd.Stage.Open(f); st.GetRootLayer().Clear()
    UsdGeom.SetStageUpAxis(st, "Z"); UsdGeom.SetStageMetersPerUnit(st, 1.); UsdPhysics.SetStageKilogramsPerUnit(st, 1.); R = "/k1"; root = UsdGeom.Xform.Define(st, R); st.SetDefaultPrim(root.GetPrim())
    for b in range(1, m.nbody):
        p = UsdGeom.Xform.Define(st, f"{R}/{nm(1, b)}"); p.AddTranslateOp().Set(Gf.Vec3d(*map(float, d.xpos[b]))); q = d.xquat[b]; p.AddOrientOp().Set(Gf.Quatf(*map(float, q))); pr = p.GetPrim(); UsdPhysics.RigidBodyAPI.Apply(pr); M = UsdPhysics.MassAPI.Apply(pr)
        M.CreateMassAttr(float(m.body_mass[b])); M.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, m.body_ipos[b]))); M.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, m.body_inertia[b]))); M.CreatePrincipalAxesAttr(Gf.Quatf(*map(float, m.body_iquat[b])))
        if nm(1, b) == "base_link": UsdPhysics.ArticulationRootAPI.Apply(pr)
    for g in range(m.ngeom):
        if not m.geom_contype[g]: continue
        s = [float(v) for v in m.geom_size[g]]; P = f"{R}/{nm(1, m.geom_bodyid[g])}/{nm(5, g)}"; t = m.geom_type[g]
        if t == mujoco.mjtGeom.mjGEOM_BOX: o = UsdGeom.Cube.Define(st, P); o.CreateSizeAttr(2.); sc = s
        elif t == mujoco.mjtGeom.mjGEOM_CYLINDER: o = UsdGeom.Cylinder.Define(st, P); o.CreateAxisAttr("Z"); o.CreateRadiusAttr(s[0]); o.CreateHeightAttr(2 * s[1]); sc = None
        elif t == mujoco.mjtGeom.mjGEOM_CAPSULE: o = UsdGeom.Capsule.Define(st, P); o.CreateAxisAttr("Z"); o.CreateRadiusAttr(s[0]); o.CreateHeightAttr(2 * s[1]); sc = None
        else: raise ValueError(t)
        o.AddTranslateOp().Set(Gf.Vec3d(*map(float, m.geom_pos[g]))); o.AddOrientOp().Set(Gf.Quatf(*map(float, m.geom_quat[g])))
        if sc: o.AddScaleOp().Set(Gf.Vec3f(*sc))
        UsdPhysics.CollisionAPI.Apply(o.GetPrim())
    for b in range(2, m.nbody):
        a = m.body_parentid[b]; j = m.body_jntadr[b]; q = Gf.Quatf(*map(float, m.body_quat[b])); L = dict(lp0=Gf.Vec3f(*map(float, m.body_pos[b])))
        if j < 0: J = UsdPhysics.FixedJoint.Define(st, f"{R}/joints/fix_{nm(1, b)}")
        else:
            J = UsdPhysics.RevoluteJoint.Define(st, f"{R}/joints/{nm(3, j)}"); J.CreateAxisAttr("Y"); assert abs(m.jnt_axis[j][1] - 1) < 1e-6
            if m.jnt_limited[j]: J.CreateLowerLimitAttr(float(m.jnt_range[j][0] * 57.29577951)); J.CreateUpperLimitAttr(float(m.jnt_range[j][1] * 57.29577951))
            D = UsdPhysics.DriveAPI.Apply(J.GetPrim(), "angular"); D.CreateTypeAttr("force"); D.CreateStiffnessAttr(0.); D.CreateDampingAttr(0.)
        J.CreateBody0Rel().SetTargets([f"{R}/{nm(1, a)}"]); J.CreateBody1Rel().SetTargets([f"{R}/{nm(1, b)}"]); J.CreateLocalPos0Attr(L["lp0"]); J.CreateLocalRot0Attr(q); J.CreateLocalPos1Attr(Gf.Vec3f(0)); J.CreateLocalRot1Attr(Gf.Quatf(1))
    st.GetRootLayer().Save(); print(name, "總質量 %.3f kg" % m.body_mass.sum(), "→", f)
if __name__ == "__main__": sys.stdout.reconfigure(encoding="utf-8"); [main(n) for n in ("k1_v7", "k1_v7_arm")]
