"""Build the self-contained Aster 61 instrument and its Isaac Sim sample stage."""

import math
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Kind, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

from .layout import (
    BLACK_FRONT, BLACK_TOP, HINGE_Y, KEY_PITCH, KEY_REAR, KEYBED_WIDTH, KEYS,
    MIDI_FIRST, MIDI_LAST, MODEL_NAME, MODEL_PRIM, RETURN_ANGLE, WHITE_FRONT, WHITE_NOTCH,
    WHITE_TOP, note_name,
)


ASSETS = Path(__file__).resolve().parents[2] / "assets" / "electronic_piano"
ASSET_NAME = f"{MODEL_PRIM}.usdc"
STUDIO_NAME = f"{MODEL_PRIM}_Studio.usda"
ROOT = Sdf.Path(f"/{MODEL_PRIM}")
WORLD = Sdf.Path("/World")


def material(stage, path, color, roughness=0.45, metal=0.0, emission=None):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path.AppendChild("Surface"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    if emission is not None:
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emission))
    mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return mat


def mesh(stage, path, points, faces, coating, normals=None):
    surface = UsdGeom.Mesh.Define(stage, path)
    vertices = Vt.Vec3fArray(points)
    surface.CreatePointsAttr(vertices)
    surface.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(vertices))
    surface.CreateFaceVertexCountsAttr([len(face) for face in faces])
    surface.CreateFaceVertexIndicesAttr([vertex for face in faces for vertex in face])
    surface.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    if normals is not None:
        surface.CreateNormalsAttr(normals)
        surface.SetNormalsInterpolation(UsdGeom.Tokens.uniform)
    UsdShade.MaterialBindingAPI.Apply(surface.GetPrim()).Bind(coating)
    return surface


def rounded_outline(x, y, width, length, radius):
    right, top = width / 2 - radius, length / 2 - radius
    corners = ((right, -top), (right, top), (-right, top), (-right, -top))
    points = []
    for quarter, (cx, cy) in enumerate(corners):
        for step in range(7):
            a = math.radians(90 * (quarter - 1) + 15 * step)
            points.append((x + cx + radius * math.cos(a), y + cy + radius * math.sin(a)))
    return points


def bevel_outline(outline, distance):
    edges = []
    for (x0, y0), (x1, y1) in zip(outline, outline[1:] + outline[:1]):
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        edges.append((-dy / length, dx / length))
    result = []
    for index, (x, y) in enumerate(outline):
        ax, ay = edges[index - 1]
        bx, by = edges[index]
        scale = distance / (1 + ax * bx + ay * by)
        result.append((x + scale * (ax + bx), y + scale * (ay + by)))
    return result


def solid(stage, path, outline, bottom, top, bevel, coating, fan_center=None):
    """Extrude a rounded outline with small highlights along its top and bottom edges."""
    inset = bevel_outline(outline, bevel)
    rings = ((inset, bottom), (outline, bottom + bevel), (outline, top - bevel), (inset, top))
    points = [Gf.Vec3f(x, y, z) for ring, z in rings for x, y in ring]
    sides = len(outline)
    faces = []
    for row in range(len(rings) - 1):
        for i in range(sides):
            next_i = (i + 1) % sides
            faces.append((row * sides + i, row * sides + next_i,
                          (row + 1) * sides + next_i, (row + 1) * sides + i))
    if fan_center is None:
        faces.extend((tuple(reversed(range(sides))), tuple(range(3 * sides, 4 * sides))))
    else:
        points.extend((Gf.Vec3f(*fan_center, bottom), Gf.Vec3f(*fan_center, top)))
        for i in range(sides):
            next_i = (i + 1) % sides
            faces.extend(((4 * sides, next_i, i), (4 * sides + 1, 3 * sides + i, 3 * sides + next_i)))
    normals = []
    for a, b, c, *_ in faces:
        normal = Gf.Cross(points[b] - points[a], points[c] - points[b])
        normals.append(normal.GetNormalized())
    return mesh(stage, path, points, faces, coating, normals)


def block(stage, path, x, y, width, length, bottom, top, radius, bevel, coating):
    return solid(stage, path, rounded_outline(x, y, width, length, radius), bottom, top, bevel, coating)


def knob(stage, path, x, y, radius, bottom, top, coating):
    outline = [(x + radius * math.cos(a * math.tau / 40), y + radius * math.sin(a * math.tau / 40))
               for a in range(40)]
    return solid(stage, path, outline, bottom, top, min(0.0008, (top - bottom) / 3), coating)


def label(stage, path, text, x, y, z, height, font, coating, *, centered=False):
    # Bake surface lettering as geometry so the USD carries no font or bitmap dependencies.
    left, top, right, bottom = font.getbbox(text)
    bitmap = Image.new("L", (right - left + 2, bottom - top + 2))
    ImageDraw.Draw(bitmap).text((1 - left, 1 - top), text, fill=255, font=font)
    scale = height / bitmap.height
    x -= bitmap.width * scale / 2 if centered else 0
    points, faces = [], []
    pixels = bitmap.load()
    for row in range(bitmap.height):
        start = None
        for column in range(bitmap.width):
            if pixels[column, row] >= 130:
                if start is None:
                    start = column
            elif start is not None:
                x0, x1 = x + scale * start, x + scale * column
                y0 = y + scale * (bitmap.height - row - 1)
                faces.append(tuple(range(len(points), len(points) + 4)))
                points.extend(((x0, y0, z), (x1, y0, z), (x1, y0 + scale, z), (x0, y0 + scale, z)))
                start = None
    return mesh(stage, path, points, faces, coating)


def surface_dots(stage, path, centers, radius, z, coating):
    points, faces = [], []
    disk = [(radius * math.cos(i * math.tau / 10), radius * math.sin(i * math.tau / 10)) for i in range(10)]
    for x, y in centers:
        faces.append(tuple(range(len(points), len(points) + len(disk))))
        points.extend((x + dx, y + dy, z) for dx, dy in disk)
    return mesh(stage, path, points, faces, coating)


def collider(stage, path, center, size, contact_offset=0.00065):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*center))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    prim = cube.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    prim.AddAppliedSchema("PhysxCollisionAPI")
    prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(contact_offset)
    prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
    return prim


def add_keys(stage, body, palette):
    key_root = UsdGeom.Xform.Define(stage, ROOT.AppendChild("Keys")).GetPath()
    joints = UsdGeom.Scope.Define(stage, ROOT.AppendChild("Joints")).GetPath()
    anchor = UsdPhysics.FixedJoint.Define(stage, joints.AppendChild("Anchor"))
    anchor.CreateBody1Rel().SetTargets([body])
    UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
    anchor.GetPrim().AddAppliedSchema("PhysxArticulationAPI")
    anchor.GetPrim().CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(False)
    for key in KEYS:
        path = key_root.AppendChild(key.prim_name)
        link = UsdGeom.Xform.Define(stage, path)
        pin_z = 0.042 if key.black else 0.037
        link.AddTranslateOp().Set(Gf.Vec3d(key.x, HINGE_Y, pin_z))
        prim = link.GetPrim()
        prim.SetDisplayName(note_name(key.midi))
        prim.CreateAttribute("piano:midiNote", Sdf.ValueTypeNames.Int, custom=True).Set(key.midi)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(0.019 if key.black else 0.032)
        prim.AddAppliedSchema("PhysxRigidBodyAPI")
        prim.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(True)
        front, rear = (BLACK_FRONT if key.black else WHITE_FRONT) - HINGE_Y, KEY_REAR - HINGE_Y
        visible = path.AppendChild("Cap")
        z_top = (BLACK_TOP if key.black else WHITE_TOP) - pin_z
        z_bottom = (0.0465 if key.black else 0.032) - pin_z
        if key.black:
            block(stage, visible, 0, (front + rear) / 2, 0.0126, rear - front, z_bottom, z_top,
                  0.0018, 0.0013, palette["BlackKey"])
            sections = [(front + 0.00065, rear - 0.0005, -0.0058, 0.0058)]
        else:
            left, right = -KEY_PITCH / 2 + 0.00048, KEY_PITCH / 2 - 0.00048
            notch = WHITE_NOTCH - HINGE_Y
            outline = [(left, front), (right, front)]
            if right > key.rear_right:
                outline.extend(((right, notch), (key.rear_right, notch)))
            outline.extend(((key.rear_right, rear), (key.rear_left, rear)))
            if left < key.rear_left:
                outline.extend(((key.rear_left, notch), (left, notch)))
            solid(stage, visible, outline, z_bottom, z_top, 0.00065, palette["Ivory"], (0, notch - 0.002))
            sections = [(front + 0.0004, notch + 0.0001, left + 0.0003, right - 0.0003),
                        (notch + 0.0001, rear - 0.0004, key.rear_left + 0.0003, key.rear_right - 0.0003)]
        collider_top = z_top - 0.00012
        for i, (y0, y1, x0, x1) in enumerate(sections):
            collider(stage, path.AppendChild(f"Contact_{i}"), ((x0 + x1) / 2, (y0 + y1) / 2, (z_bottom + collider_top) / 2),
                     (x1 - x0, y1 - y0, collider_top - z_bottom))

        joint = UsdPhysics.RevoluteJoint.Define(stage, joints.AppendChild(key.prim_name))
        joint.CreateAxisAttr("X")
        joint.CreateLowerLimitAttr(0.0)
        joint.CreateUpperLimitAttr(key.limit)
        joint.CreateBody0Rel().SetTargets([body])
        joint.CreateBody1Rel().SetTargets([path])
        joint.CreateLocalPos0Attr(Gf.Vec3f(key.x, HINGE_Y, pin_z))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0))
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(0.013 if key.black else 0.024)
        drive.CreateDampingAttr(0.000095 if key.black else 0.00028)
        drive.CreateMaxForceAttr(0.35)
        drive.CreateTargetPositionAttr(RETURN_ANGLE)


def add_chassis(stage, body, palette, font):
    def part(name, x, y, width, length, bottom, top, radius, bevel, finish):
        return block(stage, body.AppendChild(name), x, y, width, length, bottom, top, radius, bevel, palette[finish])

    half_bed = KEYBED_WIDTH / 2
    part("LowerShell", 0, 0, KEYBED_WIDTH + 0.136, 0.274, 0.006, 0.019, 0.010, 0.0023, "Shell")
    part("LowerSeam", 0, 0, KEYBED_WIDTH + 0.138, 0.275, 0.018, 0.0205, 0.010, 0.0005, "Anodized")
    part("KeyboardWell", 0, -0.043, KEYBED_WIDTH + 0.015, 0.186, 0.0200, 0.022, 0.005, 0.0007, "Dark")
    part("FrontRail", 0, -0.1335, KEYBED_WIDTH + 0.096, 0.010, 0.019, 0.035, 0.004, 0.0013, "Shell")
    part("KeyFelt", 0, 0.046, KEYBED_WIDTH + 0.001, 0.006, 0.044, 0.0555, 0.002, 0.0006, "Felt")
    part("ControlDeck", 0, 0.091, KEYBED_WIDTH + 0.105, 0.093, 0.019, 0.064, 0.006, 0.0018, "Deck")
    part("RearTrim", 0, 0.130, KEYBED_WIDTH + 0.090, 0.010, 0.061, 0.065, 0.003, 0.00065, "Anodized")
    collider(stage, body.AppendChild("BaseCollision"), (0, 0, 0.013), (KEYBED_WIDTH + 0.122, 0.266, 0.016))
    collider(stage, body.AppendChild("DeckCollision"), (0, 0.092, 0.044), (KEYBED_WIDTH + 0.087, 0.090, 0.0395))
    collider(stage, body.AppendChild("RailCollision"), (0, -0.134, 0.027), (KEYBED_WIDTH + 0.093, 0.008, 0.015))

    for sign, side in ((-1, "Left"), (1, "Right")):
        walnut_x = sign * (half_bed + 0.0555)
        part(f"{side}KeyCheek", sign * (half_bed + 0.0205), -0.049, 0.042, 0.177,
             0.019, 0.056, 0.006, 0.00145, "Deck")
        part(f"{side}Walnut", walnut_x, 0, 0.028, 0.274, 0.009, 0.066, 0.008, 0.0023, "Walnut")
        collider(stage, body.AppendChild(f"{side}CheekCollision"), (sign * (half_bed + 0.0345), 0, 0.038),
                 (0.066, 0.263, 0.045))
        for row, y in enumerate((-0.100, 0.100)):
            part(f"{side}Foot{row}", sign * (half_bed + 0.0055), y, 0.037, 0.026,
                 0.0, 0.009, 0.006, 0.0015, "Dark")
        for grain_id in range(2):
            points, faces = [], []
            for stripe in range(6):
                x0 = walnut_x + (2 * stripe + grain_id - 5.5) * 0.00161
                index = len(points)
                for i in range(43):
                    y = -0.126 + i * 0.006
                    x = x0 + 0.00029 * math.sin(y * 49 + stripe * 0.71) + 0.00016 * math.sin(y * 112 + grain_id)
                    width = 0.00009 + 0.00017 * math.sin(i * math.pi / 42) ** 2
                    points.extend(((x - width, y, 0.06602), (x + width, y, 0.06602)))
                    if i:
                        j = index + 2 * i
                        faces.append((j - 2, j - 1, j + 1, j))
            mesh(stage, body.AppendChild(f"{side}Grain{grain_id}"), points, faces, palette[f"Grain{grain_id}"])

        x = sign * 0.342
        part(f"{side}SpeakerBezel", x, 0.093, 0.184, 0.059, 0.0637, 0.0666, 0.007, 0.00085, "Dark")
        part(f"{side}SpeakerGrille", x, 0.093, 0.179, 0.054, 0.0662, 0.0677, 0.005, 0.0005, "Grille")
        holes = [(x + (column - 20 + 0.5 * (row % 2)) * 0.00395, 0.093 + (row - 5.5) * 0.00375)
                 for row in range(12) for column in range(41)]
        surface_dots(stage, body.AppendChild(f"{side}SpeakerPerforations"), holes, 0.00101, 0.06773, palette["Hole"])

    part("DisplayBezel", 0.006, 0.090, 0.149, 0.050, 0.0637, 0.0683, 0.006, 0.00105, "Dark")
    part("DisplayLens", 0.006, 0.090, 0.138, 0.039, 0.0677, 0.0690, 0.0030, 0.00038, "Lens")
    label(stage, body.AppendChild("PatchName"), "STAGE PIANO", -0.054, 0.087, 0.06904, 0.009, font, palette["DisplayInk"])
    label(stage, body.AppendChild("PatchType"), "01   ELECTRIC", -0.054, 0.076, 0.06904, 0.0044, font, palette["DisplayInk"])
    for i, length in enumerate((0.005, 0.008, 0.011, 0.014)):
        part(f"Meter{i}", 0.046 + 0.0055 * i, 0.084 + length / 2, 0.0028, length,
             0.06898, 0.06914, 0.00045, 0.00005, "DisplayInk")

    label(stage, body.AppendChild("Wordmark"), MODEL_NAME.upper(), -0.204, 0.105, 0.06406, 0.0108, font, palette["Marking"])
    label(stage, body.AppendChild("Designation"), "DIGITAL PIANO", -0.203, 0.096, 0.06406, 0.0038, font, palette["SecondaryMarking"])
    for i, finish in enumerate(("Accent", "Shell", "Shell")):
        x = -0.194 + i * 0.028
        part(f"Pad{i}", x, 0.077, 0.016, 0.012, 0.0637, 0.0687, 0.0019, 0.0009, finish)
    for x, name, legend, radius in ((0.139, "Volume", "VOLUME", 0.014), (0.188, "Tone", "TONE", 0.0105)):
        knob(stage, body.AppendChild(f"{name}Collar"), x, 0.098, radius + 0.002, 0.0638, 0.0670, palette["Dark"])
        knob(stage, body.AppendChild(name), x, 0.098, radius, 0.066, 0.079, palette["Knob"])
        part(f"{name}Index", x, 0.098 + radius * 0.50, 0.0016, 0.006, 0.07895, 0.07930, 0.0005, 0.0001, "Marking")
        label(stage, body.AppendChild(f"{name}Label"), legend, x, 0.073, 0.06406, 0.0039, font, palette["SecondaryMarking"], centered=True)
    knob(stage, body.AppendChild("ActivityLens"), 0.219, 0.091, 0.0019, 0.0639, 0.06465, palette["Accent"])
    activity = knob(stage, body.AppendChild("ActivityLight"), 0.219, 0.091, 0.0017, 0.06460, 0.06486, palette["DisplayInk"])
    activity.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    for key in KEYS[::12]:
        label(stage, body.AppendChild(f"Octave_{key.midi}"), note_name(key.midi), key.x, 0.057, 0.06406,
              0.004, font, palette["SecondaryMarking"], centered=True)


def make_asset():
    stage = Usd.Stage.CreateInMemory(ASSET_NAME)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, ROOT).GetPrim()
    root.SetDisplayName(f"{MODEL_NAME} Digital Piano")
    Usd.ModelAPI(root).SetKind(Kind.Tokens.component)
    stage.SetDefaultPrim(root)
    root.CreateAttribute("piano:firstMidiNote", Sdf.ValueTypeNames.Int, custom=True).Set(MIDI_FIRST)
    root.CreateAttribute("piano:lastMidiNote", Sdf.ValueTypeNames.Int, custom=True).Set(MIDI_LAST)

    looks = UsdGeom.Scope.Define(stage, ROOT.AppendChild("Materials")).GetPath()
    specs = {
        "Shell": ((0.030, 0.039, 0.043), 0.34, 0.28),
        "Anodized": ((0.16, 0.20, 0.205), 0.32, 0.80),
        "Deck": ((0.022, 0.031, 0.036), 0.39, 0.28),
        "Dark": ((0.007, 0.009, 0.011), 0.53),
        "Ivory": ((0.78, 0.73, 0.64), 0.275),
        "BlackKey": ((0.012, 0.016, 0.020), 0.255),
        "Felt": ((0.13, 0.031, 0.026), 0.88),
        "Walnut": ((0.170, 0.069, 0.035), 0.34),
        "Grain0": ((0.121, 0.043, 0.020), 0.37),
        "Grain1": ((0.205, 0.085, 0.045), 0.37),
        "Grille": ((0.075, 0.087, 0.091), 0.49, 0.49),
        "Hole": ((0.003, 0.004, 0.005), 0.93),
        "Lens": ((0.009, 0.043, 0.052), 0.26, 0.06, (0.012, 0.050, 0.058)),
        "DisplayInk": ((0.22, 0.62, 0.57), 0.42, 0.0, (0.32, 0.88, 0.67)),
        "Marking": ((0.63, 0.70, 0.69), 0.65),
        "SecondaryMarking": ((0.32, 0.43, 0.43), 0.65),
        "Knob": ((0.13, 0.154, 0.164), 0.30, 0.7),
        "Accent": ((0.50, 0.123, 0.059), 0.34),
    }
    palette = {name: material(stage, looks.AppendChild(name), *spec) for name, spec in specs.items()}
    body = UsdGeom.Xform.Define(stage, ROOT.AppendChild("Body")).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    UsdPhysics.MassAPI.Apply(body).CreateMassAttr(5.2)
    font_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "bahnschrift.ttf"
    font = ImageFont.truetype(str(font_path), 74) if font_path.is_file() else ImageFont.load_default(size=74)
    add_chassis(stage, body.GetPath(), palette, font)
    add_keys(stage, body.GetPath(), palette)
    return stage


def point_at(prim, eye, target):
    matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d.ZAxis()).GetInverse()
    UsdGeom.Xformable(prim).AddTransformOp().Set(matrix)


def make_studio(path):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, WORLD)
    stage.SetDefaultPrim(world.GetPrim())
    stage.SetFramesPerSecond(60)
    stage.SetTimeCodesPerSecond(60)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(216_000)
    piano = UsdGeom.Xform.Define(stage, WORLD.AppendChild(MODEL_PRIM))
    piano.GetPrim().GetReferences().AddReference(f"./{ASSET_NAME}")
    piano.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.761))

    scene = UsdPhysics.Scene.Define(stage, "/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    prim = scene.GetPrim()
    prim.AddAppliedSchema("PhysxSceneAPI")
    prim.CreateAttribute("physxScene:enableGPUDynamics", Sdf.ValueTypeNames.Bool).Set(False)
    prim.CreateAttribute("physxScene:broadphaseType", Sdf.ValueTypeNames.Token).Set("MBP")
    prim.CreateAttribute("physxScene:timeStepsPerSecond", Sdf.ValueTypeNames.UInt).Set(240)

    studio = UsdGeom.Xform.Define(stage, WORLD.AppendChild("Studio")).GetPath()
    desk = material(stage, studio.AppendChild("WorktopFinish"), (0.114, 0.174, 0.185), 0.54, 0.04)
    frame = material(stage, studio.AppendChild("TableFrameFinish"), (0.036, 0.055, 0.059), 0.61, 0.12)
    floor = material(stage, studio.AppendChild("FloorFinish"), (0.062, 0.087, 0.098), 0.79)
    block(stage, studio.AppendChild("Worktop"), 0, 0.015, 1.48, 0.60, 0.724, 0.760, 0.021, 0.0045, desk)
    collider(stage, studio.AppendChild("TableCollision"), (0, 0.015, 0.742), (1.475, 0.595, 0.036))
    block(stage, studio.AppendChild("TableFrame"), 0, 0.015, 1.416, 0.525, 0.684, 0.724, 0.016, 0.002, frame)
    for i, (x, y) in enumerate(((-0.687, -0.222), (0.687, -0.222), (-0.687, 0.25), (0.687, 0.25))):
        block(stage, studio.AppendChild(f"Leg{i}"), x, y, 0.035, 0.036, 0.0, 0.699, 0.005, 0.0014, frame)
    block(stage, studio.AppendChild("Floor"), 0, 0, 16, 16, -0.026, 0.0, 0.10, 0.004, floor)
    collider(stage, studio.AppendChild("FloorCollision"), (0, 0, -0.02), (16, 16, 0.04))

    lighting = UsdGeom.Scope.Define(stage, WORLD.AppendChild("Lighting")).GetPath()
    dome = UsdLux.DomeLight.Define(stage, lighting.AppendChild("Ambient"))
    dome.CreateIntensityAttr(285.0)
    dome.CreateColorAttr(Gf.Vec3f(0.82, 0.92, 1.0))
    for name, eye, target, width, height, intensity, color in (
        ("Key", (-0.44, -0.62, 1.65), (0, 0, 0.78), 0.91, 0.58, 1660, (1.0, 0.92, 0.84)),
        ("Fill", (0.72, -0.14, 1.30), (0.02, -0.03, 0.80), 0.66, 0.40, 680, (0.84, 0.94, 1.0)),
        ("Rim", (-0.1, 0.55, 1.47), (0, 0, 0.80), 0.86, 0.35, 1040, (0.86, 0.96, 1.0)),
    ):
        light = UsdLux.RectLight.Define(stage, lighting.AppendChild(name))
        light.CreateWidthAttr(width)
        light.CreateHeightAttr(height)
        light.CreateIntensityAttr(intensity)
        light.CreateColorAttr(Gf.Vec3f(*color))
        point_at(light.GetPrim(), eye, target)
    camera = UsdGeom.Camera.Define(stage, WORLD.AppendChild("Camera"))
    camera.CreateHorizontalApertureAttr(36.0)
    camera.CreateVerticalApertureAttr(22.5)
    camera.CreateFocalLengthAttr(50.0)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.03, 30.0))
    point_at(camera.GetPrim(), (0.43, -1.25, 1.68), (0, -0.012, 0.795))
    return stage


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    asset_path = ASSETS / ASSET_NAME
    asset = make_asset()
    if not asset.GetRootLayer().Export(str(asset_path)):
        raise RuntimeError(f"Could not write {asset_path}")
    studio_path = ASSETS / STUDIO_NAME
    studio = make_studio(studio_path)
    if not studio.GetRootLayer().Save():
        raise RuntimeError(f"Could not write {studio_path}")
    print(asset_path)
    print(studio_path)


if __name__ == "__main__":
    main()
