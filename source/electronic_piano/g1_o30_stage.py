"""Compose the seated piano scene with the official LinkerHand O30 meshes and joints."""

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import struct
from xml.etree import ElementTree

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

from source.train_workflow.utils.motion.robot_fk import robot_fk

from .build_usd import material
from .g1_preview import STAGE_FILE, ROBOT_PATH, O30_STAGE_FILE
from .g1_stage import compact_convex_hull


O30_SOURCE_COMMIT = "49f26021b0a91ff5c33150df22970c07bb548672"
HAND_MASS_KG = 0.730
FINGER_SPEED_RAD_S = 2.3871
THUMB_BEND_RAD_S = 2.3134
THUMB_SWING_RAD_S = 1.8718
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
SIDES = {"left": "lh", "right": "rh"}


def vector(element, attribute, default="0 0 0"):
    return np.fromstring(element.get(attribute, default), sep=" ")


def origin(element):
    return vector(element, "xyz"), Rotation.from_euler("xyz", vector(element, "rpy")).as_matrix()


def binary_stl(path):
    data = path.read_bytes()
    count = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + 50 * count:
        raise ValueError(f"Expected a binary STL at {path}")
    fields = [("normal", "<f4", 3), ("face", "<f4", (3, 3)), ("attributes", "<u2")]
    return np.frombuffer(data, dtype=fields, count=count, offset=84)["face"]


@dataclass(frozen=True)
class FingerJoint:
    name: str
    parent: str
    child: str
    translation: np.ndarray
    rotation: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float
    max_force: float
    speed: float


class O30Hand:
    def __init__(self, vendor, side):
        filename = f"linkerhand_O30i_{side}-0803.urdf"
        directory = vendor / f"urdf_0803-{side}" / "src" / f"linkerhand_O30i_{side}.urdf"
        self.directory = directory
        root = ElementTree.parse(directory / filename).getroot()
        self.links = {link.get("name"): link for link in root.findall("link")}
        self.joints = []
        for joint in root.findall("joint"):
            name = joint.get("name")
            limit = joint.find("limit")
            lower, upper = (float(limit.get(key)) for key in ("lower", "upper"))
            xyz, rotation = origin(joint.find("origin"))
            speed = float(limit.get("velocity"))
            if name.startswith("thumb"):
                speed = THUMB_SWING_RAD_S if name.startswith("thumb_cmc") else THUMB_BEND_RAD_S
            elif not name.endswith("_mcp_roll"):
                speed = FINGER_SPEED_RAD_S
            effort = float(limit.get("effort"))
            self.joints.append(FingerJoint(name, joint.find("parent").get("link"),
                                           joint.find("child").get("link"), xyz, rotation,
                                           vector(joint.find("axis"), "xyz"), lower, upper, effort, speed))
        self.names = [joint.name for joint in self.joints]
        self.bounds = np.array([(joint.lower, joint.upper) if joint.speed else (0., 0.)
                                for joint in self.joints]).T
        self.hulls = {}
        for name, link in self.links.items():
            faces = self.mesh_faces(link.find("collision"))
            self.hulls[name] = compact_convex_hull(np.unique(faces.reshape(-1, 3), axis=0))

    def mesh_faces(self, element):
        mesh = element.find("geometry/mesh")
        scale = vector(mesh, "scale", "1 1 1")
        xyz, rotation = origin(element.find("origin"))
        faces = binary_stl(self.directory / mesh.get("filename")) * scale @ rotation.T + xyz
        return faces[:, ::-1] if np.prod(scale) < 0 else faces

    def forward(self, angles):
        """Link transforms in the palm frame. Accept one or a batch of hand poses."""
        base = np.broadcast_to(np.eye(3), (*angles.shape[:-1], 3, 3))
        points = np.zeros((*angles.shape[:-1], 3))
        transforms = {"hand_base_link": (base, points)}
        for index, joint in enumerate(self.joints):
            parent_rot, parent_xyz = transforms[joint.parent]
            position = parent_xyz + np.einsum("...ij,j->...i", parent_rot, joint.translation)
            rotvec = angles[..., index, None] * joint.axis
            motion = Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_matrix().reshape(base.shape)
            transforms[joint.child] = (parent_rot @ joint.rotation @ motion, position)
        return transforms

    def cloud(self, transforms, name):
        rot, xyz = transforms[name]
        return self.hulls[name][0] @ rot.swapaxes(-1, -2) + xyz[..., None, :]


def matrix4(rotation, position):
    matrix = Gf.Matrix4d(1)
    matrix.SetRotate(Gf.Matrix3d(rotation.T.tolist()))
    matrix.SetTranslateOnly(Gf.Vec3d(*position))
    return matrix


def quatf(rotation):
    x, y, z, w = Rotation.from_matrix(rotation).as_quat()
    return Gf.Quatf(w, x, y, z)


def write_mesh(stage, path, points, faces):
    mesh = UsdGeom.Mesh.Define(stage, path)
    vertices = Vt.Vec3fArray.FromNumpy(points.astype(np.float32))
    mesh.CreatePointsAttr(vertices)
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(vertices))
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.astype(np.int32).ravel()))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    return mesh


def write_mass(prim, inertial, scale):
    mass = UsdPhysics.MassAPI.Apply(prim)
    xyz, rotation = origin(inertial.find("origin"))
    entries = inertial.find("inertia").attrib
    inertia = np.array([[float(entries["i" + "".join(sorted((a, b)))]) for b in "xyz"] for a in "xyz"])
    diagonal, axes = np.linalg.eigh(rotation @ inertia @ rotation.T)
    if np.linalg.det(axes) < 0:
        axes[:, -1] *= -1
    mass.CreateMassAttr(scale * float(inertial.find("mass").get("value")))
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*xyz))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*(scale * diagonal)))
    mass.CreatePrincipalAxesAttr(quatf(axes))


def write_joint(stage, path, joint, angle, parent, child):
    schema = UsdPhysics.RevoluteJoint.Define(stage, path)
    schema.CreateBody0Rel().SetTargets([parent])
    schema.CreateBody1Rel().SetTargets([child])
    schema.CreateAxisAttr("X")
    alignment = Rotation.align_vectors([joint.axis], [[1, 0, 0]])[0].as_matrix()
    schema.CreateLocalPos0Attr(Gf.Vec3f(*joint.translation))
    schema.CreateLocalRot0Attr(quatf(joint.rotation @ alignment))
    schema.CreateLocalRot1Attr(quatf(alignment))
    low, high = (joint.lower, joint.upper) if joint.speed else (0., 0.)
    schema.CreateLowerLimitAttr(np.degrees(low))
    schema.CreateUpperLimitAttr(np.degrees(high))
    prim = schema.GetPrim()
    prim.AddAppliedSchema("PhysxJointAPI")
    prim.CreateAttribute("physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float).Set(np.degrees(joint.speed))
    prim.CreateAttribute("state:angular:physics:position", Sdf.ValueTypeNames.Float, False).Set(np.degrees(angle))
    prim.CreateAttribute("state:angular:physics:velocity", Sdf.ValueTypeNames.Float, False).Set(0.)
    if joint.max_force:
        drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(np.radians(10.))
        drive.CreateDampingAttr(np.radians(.12))
        drive.CreateMaxForceAttr(joint.max_force)
        drive.CreateTargetPositionAttr(np.degrees(angle))
        drive.CreateTargetVelocityAttr(0.)


def replace_hand(stage, hand, side, angles):
    prefix = SIDES[side]
    robot = stage.GetPrimAtPath(ROBOT_PATH)
    geo, physics = robot.GetChild("Geometry"), robot.GetChild("Physics")
    hand_base = geo.GetChild(f"{prefix}_hand_base_link")
    base_matrix = np.asarray(UsdGeom.Xformable(hand_base).GetLocalTransformation()).T
    base_rot, base_xyz = base_matrix[:3, :3], base_matrix[:3, 3]
    attach = UsdPhysics.FixedJoint(physics.GetChild(f"{side}_hand_attach_joint"))
    for scope in (geo, physics):
        for prim in scope.GetChildren():
            if prim.GetName().startswith(prefix + "_"):
                prim.SetActive(False)

    path = geo.GetPath()
    hand_paths = {name: path.AppendChild(f"{prefix}_o30_{name}") for name in hand.links}
    shells = material(stage, robot.GetPath().AppendPath("Materials/O30Shell"), (.18, .21, .25), .47, .24)
    hinges = material(stage, robot.GetPath().AppendPath("Materials/O30Hinges"), (.07, .085, .10), .40, .44)
    pads = material(stage, robot.GetPath().AppendPath("Materials/O30Pads"), (.23, .27, .31), .66)
    mass_scale = HAND_MASS_KG / sum(float(link.find("inertial/mass").get("value")) for link in hand.links.values())
    for name, (rotation, translation) in hand.forward(angles).items():
        link = hand.links[name]
        path = hand_paths[name]
        body = UsdGeom.Xform.Define(stage, path)
        body.MakeMatrixXform().Set(matrix4(base_rot @ rotation, base_xyz + base_rot @ translation))
        prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        write_mass(prim, link.find("inertial"), mass_scale)
        faces = hand.mesh_faces(link.find("visual"))
        points, indices = np.unique(faces.reshape(-1, 3), return_inverse=True, axis=0)
        visual = write_mesh(stage, path.AppendChild("Visual"), points, indices.reshape(-1, 3))
        finish = pads if name.endswith("_distal") else hinges if "metacarpals" in name else shells
        UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(finish)
        hull = write_mesh(stage, path.AppendChild("Collider"), *hand.hulls[name])
        hull.CreatePurposeAttr(UsdGeom.Tokens.guide)
        hull.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        collider = hull.GetPrim()
        UsdPhysics.CollisionAPI.Apply(collider)
        UsdPhysics.MeshCollisionAPI.Apply(collider).CreateApproximationAttr("convexHull")
        collider.AddAppliedSchema("PhysxCollisionAPI")
        collider.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(.0008)
        collider.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.)
        if name.endswith("_distal"):
            prim.AddAppliedSchema("PhysxContactReportAPI")
            prim.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.)
    attach.CreateBody1Rel().SetTargets([hand_paths["hand_base_link"]])
    for joint, angle in zip(hand.joints, angles, strict=True):
        write_joint(stage, physics.GetPath().AppendChild(f"{prefix}_o30_{joint.name}"),
                    joint, angle, hand_paths[joint.parent], hand_paths[joint.child])


def build(vendor, arm_angles, finger_angles, output=O30_STAGE_FILE):
    # Store the CAD mesh data in a crate; the entry USD retains the original piano scene.
    rig_file = output.with_name(output.stem + "_hands.usdc")
    rig = Sdf.Layer.FindOrOpen(str(rig_file)) if rig_file.exists() else Sdf.Layer.CreateNew(str(rig_file))
    rig.Clear()
    root = Sdf.Layer.FindOrOpen(str(output)) if output.exists() else Sdf.Layer.CreateNew(str(output))
    pad_contact_layer = O30_STAGE_FILE.with_name("G1_O30_Aster61_pad_contact.usda")
    root.subLayerPaths = [os.path.relpath(path, output.parent).replace(os.sep, "/")
                          for path in (pad_contact_layer, rig_file, STAGE_FILE)]
    root.defaultPrim = "World"
    root.customLayerData = {"o30VendorCommit": O30_SOURCE_COMMIT, "o30HandMassKg": HAND_MASS_KG}
    original_layer = Sdf.Layer.FindOrOpen(str(STAGE_FILE))
    for name in ("startTimeCode", "endTimeCode", "timeCodesPerSecond", "framesPerSecond"):
        setattr(root, name, getattr(original_layer, name))
    stage = Usd.Stage.Open(root)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    stage.SetEditTarget(rig)
    robot = stage.GetPrimAtPath(ROBOT_PATH)
    physics, geometry = robot.GetChild("Physics"), robot.GetChild("Geometry")
    angles = {}
    for joint in physics.GetChildren():
        state = joint.GetAttribute("state:angular:physics:position")
        if state:
            name = joint.GetName()
            angles[name] = arm_angles.get(name, np.radians(state.Get()))
            if name in arm_angles:
                state.Set(np.degrees(angles[name]))
                drive = UsdPhysics.DriveAPI(joint, "angular")
                drive.CreateTargetPositionAttr(np.degrees(angles[name]))
                drive.CreateStiffnessAttr(np.radians(900. if "wrist" in name else 2300.))
    original_asset = STAGE_FILE.parent.parent / "g1_plus_o6" / "g1_plus_o6_dance.usda"
    rotations, positions = robot_fk(str(original_asset), tuple(angles), np.array([list(angles.values())]))
    limb_links = tuple(f"{side}_{segment}" for side in SIDES for segment in ("shoulder", "elbow", "wrist"))
    for link, position in positions.items():
        if link.startswith((*limb_links, "lh_", "rh_")):
            geometry.GetChild(link).GetAttribute("xformOp:transform").Set(matrix4(rotations[link][0], position[0]))
    for side in SIDES:
        replace_hand(stage, O30Hand(vendor, side), side, finger_angles[side])
    rig.Save()
    root.Save()


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vendor", type=Path, help="O30 directory in the official LinkerHand URDF repository")
    parser.add_argument("calibration", type=Path, help="Fitted keyboard arm and hand rest angles")
    args = parser.parse_args()
    record = json.loads(args.calibration.read_text(encoding="utf-8"))
    build(args.vendor, record["rest_arm"], {side: np.array(values) for side, values in record["rest_hand"].items()})


if __name__ == "__main__":
    main()
