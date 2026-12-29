"""R1-only PhysX variant of the released MimicNow G1."""
from pathlib import Path
import json
import sys
from official_base import O, ROOT

USD = Path(__file__).with_name("g1_physx.usda").resolve()


def configure(cfg):
    sys.path.insert(0, str(O))
    from mimicnow import robot as bot
    from source.train_workflow.utils.playback.baseline import playback_baseline
    old = cfg.scene.robot
    names = bot.G1_JOINT_NAMES
    init = old.init_state.replace(joint_pos=dict(zip(names, map(float, playback_baseline(names)))))
    cfg.scene.robot = bot.G1_CFG.replace(
        prim_path=old.prim_path, init_state=init,
        spawn=bot.G1_CFG.spawn.replace(usd_path=str(USD), variants={"Physics":"physx"},
                                       activate_contact_sensors=True))
    cfg.actions.joint_pos.reference_only_joint_name_expr = []
    import re
    for term in (cfg.events.reset_robot_joints, cfg.observations.policy.joint_pos,
                 cfg.observations.policy.joint_vel):
        key = "joint_noise_scale_by_expr"
        term.params[key] = {expr: scale for expr, scale in term.params[key].items()
                            if any(re.fullmatch(expr, name) for name in names)}
    for side in ("left", "right"):
        sensor = getattr(cfg.scene, f"jump_{side}_ground")
        sensor.prim_path = "{ENV_REGEX_NS}/Robot/Geometry/pelvis/" + "/".join(
            f"{side}_{joint}_link" for joint in
            ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"))


def masses(path):
    from pxr import Usd, UsdPhysics
    stage = Usd.Stage.Open(str(path))
    return {p.GetName(): p.GetAttribute("physics:mass").Get() for p in stage.Traverse()
            if p.HasAPI(UsdPhysics.RigidBodyAPI)}


def audit(robot, folder):
    import numpy as np
    from mimicnow import robot as bot
    from isaaclab.actuators import ImplicitActuatorCfg
    expected = masses(USD)
    previous = masses(ROOT / "assets/g1_plus_o6/g1_plus_o6_dance.usda")
    actual = robot.data.body_mass.torch.cpu().numpy()
    names = list(robot.body_names)
    fields = ("joint_stiffness", "joint_damping", "joint_armature", "joint_effort_limits", "joint_vel_limits")
    values = np.stack([getattr(robot.data, key).torch.cpu().numpy() for key in fields], axis=-1)
    targets = []
    for name in robot.joint_names:
        effort, velocity, arm = bot.motor_of(name)
        targets.append([bot._kp(arm), bot._kd(arm), arm, effort, velocity])
    report = dict(usd_kg=expected, previous_usd_kg=previous, runtime_kg=dict(zip(names, actual[0].tolist())),
                  total_kg=actual.sum(1).tolist(), fields=fields, targets=dict(zip(robot.joint_names, targets)),
                  measured=dict(zip(robot.joint_names, values[0].tolist())))
    (folder/"dynamics.json").write_text(json.dumps(report, indent=2))
    if len(robot.joint_names) != 29 or not all(isinstance(a, ImplicitActuatorCfg)
                                                for a in robot.cfg.actuators.values()):
        raise ValueError("Unexpected official actuators")
    if set(names) != set(expected) or not np.allclose(actual, [expected[n] for n in names], atol=1e-6):
        raise ValueError("PhysX body masses differ from official USD")
    if not np.allclose(values, targets, atol=1e-6):
        raise ValueError("PhysX drives differ from official settings")
    print("Verified 29 implicit drives and per-body masses:", report["total_kg"], flush=True)

