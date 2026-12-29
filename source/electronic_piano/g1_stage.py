"""Build the G1+ and O6 hand demonstration scene for Aster 61."""

import numpy as np
from scipy.spatial import ConvexHull
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

from source.train_workflow.utils.motion.robot_fk import robot_fk
from source.train_workflow.utils.retarget.upper_body_ik import read_joints

from .build_usd import ASSETS, STUDIO_NAME, block, collider, material, point_at
from .g1_song import ARM_JOINTS
from .layout import MODEL_PRIM


ROBOT_ASSET = "../g1_plus_o6/g1_plus_o6_dance.usda"
ROBOT_PATH = Sdf.Path("/World/G1Plus")
SCENE_NAME = "G1_Aster61.usda"
PELVIS_HEIGHT = 0.53654127
ROOT_Y = -0.510
SEAT_TOP = 0.385
STAND_TOP = 0.640
ARM_ANGLES = {
    "left": (-0.22403909, 0.10623012, -0.02504508, -0.46742001, 1.52065835, 0.12196620, -0.71224314),
    "right": (-0.65307778, -0.17970451, 0.22470200, 0.01387222, -1.43250561, 0.38912758, 0.61927873),
}
STRIKES = {"lh": (57, 0.570), "rh": (73, 0.545)}
O6_FINGER_SPEED_RAD_S = 1.3


def seated_angles(joints, physics):
    angles = dict.fromkeys((joint.name for joint in joints if joint.axis is not None), 0.0)
    angles.update(waist_pitch_joint=0.075, neck_pitch_joint=-0.05876030, neck_yaw_joint=-0.04554100)
    for side, sign in (("left", 1), ("right", -1)):
        for name, angle in zip(ARM_JOINTS, ARM_ANGLES[side], strict=True):
            angles[f"{side}_{name}_joint"] = angle
        leg = {"hip_pitch": -1.305, "hip_roll": sign * 0.058, "hip_yaw": sign * 0.18818583,
               "knee": 1.415, "ankle_pitch": -0.11137736, "ankle_roll": sign * 0.18214131}
        angles.update({f"{side}_{name}_joint": angle for name, angle in leg.items()})

    for prefix, yaw, pitch in (("lh", 0.23103448, 0.06608696), ("rh", 0.20, 0.40)):
        for finger, value in (("index", 0.270), ("middle", 0.110), ("ring", 0.125), ("pinky", 0.150)):
            angles[f"{prefix}_{finger}_mcp_pitch"] = value
        angles[f"{prefix}_thumb_cmc_yaw"] = yaw
        angles[f"{prefix}_thumb_cmc_pitch"] = pitch

    for name in angles:
        prim = physics.GetChild(name)
        mimic = next((rel for rel in prim.GetRelationships() if rel.GetName().startswith("physxMimicJoint:")
                      and rel.GetName().endswith(":referenceJoint")), None)
        if mimic:
            reference = mimic.GetTargets()[0].name
            instance = mimic.GetName().rsplit(":", 1)[0]
            gearing = prim.GetAttribute(f"{instance}:gearing").Get()
            offset = prim.GetAttribute(f"{instance}:offset").Get()
            angles[name] = -gearing * angles[reference] - np.radians(offset)
            # The original compliant coupling sags under gravity at a piano-ready angle.
            # Keep the O6 gearing and increase stiffness and damping for this contact task.
            prim.GetAttribute(f"{instance}:naturalFrequency").Set(220.0)
            prim.GetAttribute(f"{instance}:dampingRatio").Set(1.05)
    return angles


def set_pose_and_drives(stage, robot, source_path):
    physics = robot.GetChild("Physics")
    geometry = robot.GetChild("Geometry")
    joints = read_joints(source_path)
    angles = seated_angles(joints, physics)
    for joint in joints:
        if joint.axis is None:
            continue
        prim = physics.GetChild(joint.name)
        angle = angles[joint.name]
        if not joint.lower - 1e-7 <= angle <= joint.upper + 1e-7:
            raise ValueError(f"Seated target outside joint limits: {joint.name}")
        prim.CreateAttribute("state:angular:physics:position", Sdf.ValueTypeNames.Float, custom=False).Set(float(np.degrees(angle)))
        prim.CreateAttribute("state:angular:physics:velocity", Sdf.ValueTypeNames.Float, custom=False).Set(0.0)
        if not prim.HasAPI(UsdPhysics.DriveAPI, "angular"):
            continue
        drive = UsdPhysics.DriveAPI(prim, "angular")
        name = joint.name
        if name.startswith(("lh_", "rh_")):
            stiffness, damping = 7.0, 0.025
            drive.CreateMaxForceAttr(0.42)
            if name.endswith("_mcp_pitch"):
                prim.GetAttribute("physxJoint:maxJointVelocity").Set(float(np.degrees(O6_FINGER_SPEED_RAD_S)))
        elif "wrist" in name:
            stiffness, damping = 300.0, 9.0
        elif "shoulder" in name or "elbow" in name:
            stiffness, damping = 850.0, 24.0
        elif name.startswith("waist_"):
            # Hold the seated torso against reactions from the playing arms.
            stiffness, damping = 22000.0, 230.0
        elif name.startswith("neck_"):
            stiffness, damping = 2000.0, 20.0
        else:
            stiffness, damping = 1050.0, 32.0
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(float(np.radians(stiffness)))
        drive.CreateDampingAttr(float(np.radians(damping)))
        drive.CreateTargetPositionAttr(float(np.degrees(angle)))
        drive.CreateTargetVelocityAttr(0.0)

    rotations, positions = robot_fk(str(source_path), tuple(angles), np.array([list(angles.values())]))
    for link in positions:
        if link == "pelvis":
            continue
        matrix = Gf.Matrix4d(1.0)
        matrix.SetRotate(Gf.Matrix3d(rotations[link][0].T.tolist()))
        matrix.SetTranslateOnly(Gf.Vec3d(*positions[link][0]))
        geometry.GetChild(link).GetAttribute("xformOp:transform").Set(matrix)

    pelvis = geometry.GetChild("pelvis")
    pelvis.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    pelvis.RemoveAppliedSchema("NewtonArticulationRootAPI")
    fixed = UsdPhysics.FixedJoint.Define(stage, physics.GetPath().AppendChild("SeatedBase"))
    fixed.CreateBody1Rel().SetTargets([pelvis.GetPath()])
    root = fixed.GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(root)
    root.AddAppliedSchema("PhysxArticulationAPI")
    root.CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(False)
    root.CreateAttribute("physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(48)
    root.CreateAttribute("physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(4)

    for prefix, (midi, angle) in STRIKES.items():
        link = geometry.GetChild(f"{prefix}_index_distal")
        link.AddAppliedSchema("PhysxContactReportAPI")
        link.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.0)
        drive = physics.GetChild(f"{prefix}_index_mcp_pitch")
        drive.CreateAttribute("piano:strikePosition", Sdf.ValueTypeNames.Float, custom=True).Set(float(np.degrees(angle)))
        drive.CreateAttribute("piano:midiNote", Sdf.ValueTypeNames.Int, custom=True).Set(midi)


def compact_convex_hull(points):
    # Support points retain the contours of the O6 pad with a small PhysX hull.
    hull = ConvexHull(points)
    surface = points[hull.vertices]
    count = 174
    height = 1 - 2 * (np.arange(count) + 0.5) / count
    azimuth = np.pi * (3 - np.sqrt(5)) * np.arange(count)
    radius = np.sqrt(1 - height**2)
    normals = np.column_stack((np.cos(azimuth) * radius, np.sin(azimuth) * radius, height))
    normals = np.vstack((normals, np.eye(3), -np.eye(3)))
    vertices = surface[np.unique(np.argmax(surface @ normals.T, axis=0))]
    cooked = ConvexHull(vertices)
    faces = cooked.simplices.copy()
    points_by_face = vertices[faces]
    winding = np.cross(points_by_face[:, 1] - points_by_face[:, 0], points_by_face[:, 2] - points_by_face[:, 0])
    reversed_ = np.einsum("ij,ij->i", winding, cooked.equations[:, :3]) < 0
    faces[reversed_] = faces[reversed_, ::-1]
    return vertices, faces


def add_hand_collision(stage, robot, source_path):
    # Keep the original CAD visuals and replace the authored hand collider groups in this scene layer.
    source = Usd.Stage.Open(str(source_path))
    src_geometry = source.GetDefaultPrim().GetChild("Geometry")
    cache = UsdGeom.XformCache()
    for src_link in src_geometry.GetChildren():
        name = src_link.GetName()
        if not name.startswith(("lh_", "rh_")):
            continue
        dst = robot.GetChild("Geometry").GetChild(name)
        inverse = np.asarray(cache.GetLocalToWorldTransform(src_link).GetInverse()).T
        points = []
        for prim in Usd.PrimRange(src_link.GetChild("visuals"), Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Mesh):
                matrix = inverse @ np.asarray(cache.GetLocalToWorldTransform(prim)).T
                raw = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
                points.append(raw @ matrix[:3, :3].T + matrix[:3, 3])
        vertices, faces = compact_convex_hull(np.concatenate(points))
        for prim in Usd.PrimRange(dst.GetChild("collisions")):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        pad = UsdGeom.Mesh.Define(stage, dst.GetPath().AppendChild("O6Collider"))
        xyz = Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32))
        pad.CreatePointsAttr(xyz)
        pad.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(xyz))
        pad.CreateFaceVertexCountsAttr([3] * len(faces))
        pad.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.astype(np.int32).ravel()))
        pad.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        pad.CreatePurposeAttr(UsdGeom.Tokens.guide)
        pad.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        prim = pad.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        prim.AddAppliedSchema("PhysxCollisionAPI")
        prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.0008)
        prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)


def add_bench(stage):
    bench = UsdGeom.Xform.Define(stage, "/World/PianoBench").GetPath()
    upholstery = material(stage, bench.AppendChild("Upholstery"), (0.037, 0.049, 0.050), 0.66)
    frame = material(stage, bench.AppendChild("FrameFinish"), (0.105, 0.063, 0.042), 0.36, 0.39)
    seat_y = -0.576
    block(stage, bench.AppendChild("Cushion"), 0, seat_y, 0.465, 0.270, SEAT_TOP - 0.040, SEAT_TOP,
          0.029, 0.009, upholstery)
    block(stage, bench.AppendChild("Frame"), 0, seat_y, 0.425, 0.232, 0.313, SEAT_TOP - 0.035,
          0.014, 0.0025, frame)
    collider(stage, bench.AppendChild("SeatCollider"), (0, seat_y, SEAT_TOP - 0.020), (0.435, 0.240, 0.040))
    for i, (x, y) in enumerate(((-0.185, -0.665), (0.185, -0.665), (-0.185, -0.487), (0.185, -0.487))):
        block(stage, bench.AppendChild(f"Leg{i}"), x, y, 0.038, 0.034, 0, 0.330, 0.005, 0.0018, frame)
        collider(stage, bench.AppendChild(f"LegCollider{i}"), (x, y, 0.160), (0.035, 0.032, 0.320))


def fit_studio(stage):
    studio = Sdf.Path("/World/Studio")
    desk = UsdShade.Material.Get(stage, studio.AppendChild("WorktopFinish"))
    frame = UsdShade.Material.Get(stage, studio.AppendChild("TableFrameFinish"))
    floor = UsdShade.Material.Get(stage, studio.AppendChild("FloorFinish"))
    piano = stage.GetPrimAtPath(f"/World/{MODEL_PRIM}")
    piano.GetAttribute("xformOp:translate").Set(Gf.Vec3d(0, 0, STAND_TOP + 0.001))
    block(stage, studio.AppendChild("Worktop"), 0, 0.022, 1.22, 0.36, STAND_TOP - 0.036, STAND_TOP,
          0.021, 0.0045, desk)
    collision = stage.GetPrimAtPath(studio.AppendChild("TableCollision"))
    collision.GetAttribute("xformOp:translate").Set(Gf.Vec3d(0, 0.022, STAND_TOP - 0.018))
    collision.GetAttribute("xformOp:scale").Set(Gf.Vec3f(1.215, 0.355, 0.036))
    block(stage, studio.AppendChild("TableFrame"), 0, 0.032, 1.155, 0.30, STAND_TOP - 0.076, STAND_TOP - 0.036,
          0.014, 0.002, frame)
    for i, (x, y) in enumerate(((-0.54, -0.092), (0.54, -0.092), (-0.54, 0.154), (0.54, 0.154))):
        block(stage, studio.AppendChild(f"Leg{i}"), x, y, 0.035, 0.036, 0.0, STAND_TOP - 0.061, 0.005, 0.0014, frame)
    block(stage, studio.AppendChild("Floor"), 0, 0, 100, 100, -0.026, 0.0, 0.10, 0.004, floor)


def add_cameras(stage, robot):
    for name, eye, target, focal in (
        ("G1Overview", (1.83, 0.69, 1.32), (0, -0.258, 0.545), 38.5),
        ("G1Fingers", (0.44, 0.360, 1.125), (-0.015, -0.103, 0.714), 49.0),
    ):
        camera = UsdGeom.Camera.Define(stage, f"/World/{name}")
        camera.CreateHorizontalApertureAttr(36.0)
        camera.CreateVerticalApertureAttr(22.5)
        camera.CreateFocalLengthAttr(focal)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.02, 100))
        point_at(camera.GetPrim(), eye, target)

    head = robot.GetChild("Geometry").GetChild("head_link")
    optical_frame = head.GetChild("camera_left_reference_link")
    if not optical_frame:
        raise RuntimeError("The G1+ asset is missing its left head camera frame")
    head_camera = UsdGeom.Camera.Define(stage, optical_frame.GetPath().AppendChild("HeadCamera"))
    head_camera.GetPrim().SetDisplayName("G1+ Left Head Camera")
    head_camera.CreateHorizontalApertureAttr(36.0)
    head_camera.CreateVerticalApertureAttr(22.5)
    head_camera.CreateFocalLengthAttr(17.0)
    head_camera.CreateClippingRangeAttr(Gf.Vec2f(0.018, 20.0))
    # The reference frame looks along +X. A USD camera looks along its local -Z.
    point_at(head_camera.GetPrim(), (0, 0, 0), (1, 0, 0))

    light = UsdLux.RectLight.Define(stage, "/World/Lighting/PlayerFill")
    light.CreateWidthAttr(1.08)
    light.CreateHeightAttr(0.76)
    light.CreateIntensityAttr(760.0)
    light.CreateColorAttr(Gf.Vec3f(1.0, 0.93, 0.86))
    point_at(light.GetPrim(), (0.56, -1.12, 1.45), (0, ROOT_Y, 0.69))


def main():
    path = ASSETS / SCENE_NAME
    source_path = (ASSETS / ROBOT_ASSET).resolve()
    stage = Usd.Stage.CreateNew(str(path))
    layer = stage.GetRootLayer()
    layer.subLayerPaths.append(f"./{STUDIO_NAME}")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetFramesPerSecond(60)
    stage.SetTimeCodesPerSecond(60)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(216_000)

    xform = UsdGeom.Xform.Define(stage, ROBOT_PATH)
    robot = xform.GetPrim()
    robot.GetReferences().AddReference(ROBOT_ASSET)
    robot.SetDisplayName("Unitree G1+ with O6 Hands")
    xform.AddTranslateOp().Set(Gf.Vec3d(0.0, ROOT_Y, PELVIS_HEIGHT))
    xform.AddRotateZOp().Set(90.0)
    set_pose_and_drives(stage, robot, source_path)
    add_hand_collision(stage, robot, source_path)
    add_bench(stage)
    fit_studio(stage)
    add_cameras(stage, robot)
    if not layer.Save():
        raise RuntimeError(f"Could not save {path}")
    print(path)


if __name__ == "__main__":
    main()
