# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Shared and historical G1 VMD training environment configs.

* ``G1VmdTrainBaseEnvCfg`` - shared sim/obs/reward defaults for dance tracking.
* ``G1VmdTrainC1EnvCfg`` - C1 floating-root residual env (legs learn around
  H5 reference; arms+waist frozen) with alive/fall terminations and root tracking.
* ``G1VmdTrainC2EnvCfg`` - C2 full-window env with end-of-motion hold timeout
  and stronger root tracking rewards.
"""

from __future__ import annotations

import os

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.visualizers import VisualizerCfg
from isaaclab_physx.physics import PhysxCfg
from source.pmx_prototype.training.ppo_defaults import DEFAULT_TRAIN_ENVS
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from source.my_task.terrain import LoweredGroundTerrainImporter, LoweredGroundTerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR, ISAAC_NUCLEUS_DIR
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from source.my_task import mdp
from source.my_task.robots.g1_29dof_o6_cfg import G1_29DOF_O6_CFG
from source.my_task.g1_replay_env_cfg import G1_TPOSE_INIT_STATE
from source.my_task.robots.actuator_pd import apply_robot_pd_profile
from source.my_task.mdp.actions import (
    ReferenceResidualJointPositionAction,
    ReferenceResidualJointPositionActionCfg,
)
from source.paths import DANCE_DIR

from source.my_task.mdp.joint_groups import (
    C1_JOINT_POS_OBS_NOISE,
    C1_JOINT_VEL_OBS_NOISE,
    C1_OBS_NOISE_SCALE_BY_EXPR,
    C1_RESET_NOISE_SCALE_BY_EXPR,
    C1_OBS_NOISE_SCALE_BY_EXPR,
    G1_ARM_ONLY_JOINT_EXPR,
    G1_HAND_JOINT_EXPR,
    G1_LEG_JOINT_EXPR,
    G1_POLICY_BODY_JOINT_EXPR,
    G1_WAIST_JOINT_EXPR,
)


DEFAULT_DANCE_H5 = os.path.join(DANCE_DIR, "you_are_important.h5")
DEFAULT_WINDOW_SECONDS = 10.0

# C1-only tuning (floating root): smaller action scale + stronger smoothness penalties.
C1_ACTION_SCALE = 0.5 # 0.5
# Smoothness penalties (balanced anti-jitter vs jump explosiveness):
C1_ACTION_RATE_L2_WEIGHT = -0.03
C1_ACTION_L2_WEIGHT = -1.0e-4
C1_ALIVE_WEIGHT = 2.0
C1_TERMINATED_PENALTY_WEIGHT = -1.0
C1_ROOT_YAW_TRACK_WEIGHT = 10.0
C1_ROOT_YAW_TRACK_SIGMA = 0.08
C1_ROOT_XY_TRACK_WEIGHT = 25.0
C1_ROOT_XY_TRACK_SIGMA = 0.08
C1_ROOT_Z_TRACK_WEIGHT = 1.0
C1_ROOT_Z_TRACK_SIGMA = 0.10
# C1 joint tracking group weights (lower body): ankles are down-weighted.
C1_TRACKING_LOWER_BODY_WEIGHT = 2.5
C1_TRACKING_ANKLE_WEIGHT = 0.5
# Hip yaw: lower than pitch/roll so policy can deviate to correct root heading.
C1_TRACKING_HIP_YAW_WEIGHT = 1.0
# C1 terminations: relaxed for dance (squat / lean / low CoM).
C1_FALL_MINIMUM_HEIGHT = 0.3
C1_BAD_ORIENTATION_LIMIT_ANGLE = 1.5
# C1 random-segment training defaults.
C1_RANDOM_MOTION_START = True
C1_TRAIN_SEGMENT_SECONDS = 2.0
C1_EPISODE_LENGTH_CURRICULUM_SPEC = "0:3,5000:full"
# C1: arms+waist track H5 open-loop; legs get reset/obs noise.
C1_RESET_JOINT_POS_NOISE = 0.05
# C1 residual defaults: arms+waist frozen; legs learn residual around q_ref.
C1_RESIDUAL_ALPHA = 0.38
# Residual variant: stronger tracking signal + slightly looser sigma for gradient when balancing.
C1_RESIDUAL_JOINT_TRACK_WEIGHT = 30.0
C1_RESIDUAL_JOINT_TRACK_SIGMA = 0.12
# C2 defaults: full-window (no random start/length) + stronger root XY/yaw tracking.
C2_ALIVE_WEIGHT = 10.0
C2_TERMINATED_PENALTY_WEIGHT = -5.0
C2_END_HOLD_SECONDS = 2.0
# After motion window ends in curriculum ``start:full``, keep last ref frame this long.
C1_FULL_WINDOW_HOLD_SECONDS = 2.0

##
# Scene definition
##


def _vmd_train_terrain_cfg(*, ground_z_offset: float) -> LoweredGroundTerrainImporterCfg:
    return LoweredGroundTerrainImporterCfg(
        class_type=LoweredGroundTerrainImporter,
        prim_path="/World/ground",
        terrain_type="plane",
        terrain_generator=None,
        collision_group=-1,
        ground_z_offset=ground_z_offset,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=0.95,
            dynamic_friction=0.9,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )


def _g1_vmd_train_robot_cfg() -> ArticulationCfg:
    """G1 O6 (29DoF) with deploy PD profile for training."""
    return apply_robot_pd_profile(
        G1_29DOF_O6_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot",
            init_state=G1_TPOSE_INIT_STATE,
        ),
        "deploy",
        o6_hands=True,
    )


@configclass
class G1VmdTrainSceneCfg(InteractiveSceneCfg):
    """G1 dance scene: flat ground + single G1 with the T-pose init state."""

    terrain = _vmd_train_terrain_cfg(ground_z_offset=0.0)

    robot: ArticulationCfg = _g1_vmd_train_robot_cfg()

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class ActionsCfg:
    """Joint position control. Absolute action = default + scale * raw_action."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=0.5,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    """Policy/critic observations.

    Policy observation layout (concatenated, ``concatenate_terms=True``):
        joint_pos_rel, joint_vel_rel, projected_gravity, last_action,
        ref_joint_pos_rel (current step),
        ref_joint_pos_rel_next (current step + 1),
        motion_phase, root_xy_error, root_yaw_error_sin_cos.
    """

    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.1, n_max=0.1))
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05)
        )
        actions = ObsTerm(func=mdp.last_action)
        ref_joint_pos = ObsTerm(
            func=mdp.ref_joint_pos_rel,
            params={"h5_path": DEFAULT_DANCE_H5, "window_seconds": DEFAULT_WINDOW_SECONDS},
        )
        ref_joint_pos_next = ObsTerm(
            func=mdp.ref_joint_pos_rel_next,
            params={
                "h5_path": DEFAULT_DANCE_H5,
                "window_seconds": DEFAULT_WINDOW_SECONDS,
                "lookahead": 1,
            },
        )
        phase = ObsTerm(
            func=mdp.motion_phase,
            params={"h5_path": DEFAULT_DANCE_H5, "window_seconds": DEFAULT_WINDOW_SECONDS},
        )
        root_xy_error = ObsTerm(
            func=mdp.root_xy_error,
            params={"h5_path": DEFAULT_DANCE_H5, "window_seconds": DEFAULT_WINDOW_SECONDS},
        )
        root_yaw_error = ObsTerm(
            func=mdp.root_yaw_error_sin_cos,
            params={"h5_path": DEFAULT_DANCE_H5, "window_seconds": DEFAULT_WINDOW_SECONDS},
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    """Shared reward set: joint tracking + small action regularizers."""

    joint_pos_tracking = RewTerm(
        func=mdp.joint_pos_tracking_exp,
        weight=1.0,
        params={
            "h5_path": DEFAULT_DANCE_H5,
            "window_seconds": DEFAULT_WINDOW_SECONDS,
            "sigma": 0.25,
        },
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    action_l2 = RewTerm(func=mdp.action_l2, weight=-1.0e-4)


@configclass
class TerminationsCfg:
    """Base terminations: only timeout."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class EventCfg:
    """Reset event: set joints to motion's first frame plus small noise."""

    reset_robot_joints = EventTerm(
        func=mdp.reset_to_motion_start,
        mode="reset",
        params={
            "h5_path": DEFAULT_DANCE_H5,
            "window_seconds": DEFAULT_WINDOW_SECONDS,
            "joint_pos_noise": 0.05,
        },
    )


def _c1_joint_pos_action_cfg() -> ReferenceResidualJointPositionActionCfg:
    return ReferenceResidualJointPositionActionCfg(
        class_type=ReferenceResidualJointPositionAction,
        asset_name="robot",
        joint_names=G1_POLICY_BODY_JOINT_EXPR,
        scale=C1_ACTION_SCALE,
        use_default_offset=False,
        # Arms+waist in policy action (frozen); legs learn residual; hands reference-only.
        frozen_joint_name_expr=G1_ARM_ONLY_JOINT_EXPR + G1_WAIST_JOINT_EXPR,
        reference_only_joint_name_expr=G1_HAND_JOINT_EXPR,
        residual_joint_name_expr=G1_LEG_JOINT_EXPR,
        use_reference_residual=True,
        residual_alpha=C1_RESIDUAL_ALPHA,
        motion_h5_path=DEFAULT_DANCE_H5,
        motion_window_seconds=DEFAULT_WINDOW_SECONDS,
        # C1: keep root physics-driven (no per-step teleport / PD-style tracking).
        track_root_reference=False,
    )


@configclass
class C1ActionsCfg(ActionsCfg):
    """C1 residual control: legs track reference + policy residual; arms+waist frozen."""

    joint_pos = _c1_joint_pos_action_cfg()


@configclass
class C1EventCfg(EventCfg):
    """C1 reset: arms and waist exact reference; legs full noise."""

    reset_robot_joints = EventTerm(
        func=mdp.reset_to_motion_start,
        mode="reset",
        params={
            "h5_path": DEFAULT_DANCE_H5,
            "window_seconds": DEFAULT_WINDOW_SECONDS,
            "joint_pos_noise": C1_RESET_JOINT_POS_NOISE,
            "reset_root_to_motion_quat": True,
            # Sync root translation to H5 at reset; episode root is physics-driven (not fix_root_link).
            "reset_root_to_motion_pose": True,
            "joint_noise_scale_by_expr": C1_RESET_NOISE_SCALE_BY_EXPR,
            "random_start": C1_RANDOM_MOTION_START,
            "auto_motion_start_weight": False,
            "auto_motion_start_weight_lookahead_seconds": 3.0,
            "auto_motion_start_weight_top_ratio": 0.25,
            "segment_seconds": C1_TRAIN_SEGMENT_SECONDS,
        },
    )


##
# Environment configurations
##


@configclass
class G1VmdTrainBaseEnvCfg(ManagerBasedRLEnvCfg):
    """Shared dance-tracking env defaults (sim timing, obs layout, base rewards).

    C1/C2 inherit and override actions, events, terminations, and rewards.
    """

    scene: G1VmdTrainSceneCfg = G1VmdTrainSceneCfg(num_envs=DEFAULT_TRAIN_ENVS, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    full_neck_reference: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        # 120 Hz physics, 30 Hz policy actions, and 60 Hz viewport rendering.
        self.sim.dt = 1.0 / 120.0
        self.decimation = 4
        self.sim.render_interval = 2
        self.sim.physics = PhysxCfg()
        self.sim.use_newton_actuators = False
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(0.0, 11.0, 5.0), lookat=(0.0, 0.0, -5.0))
        # Increase PhysX GPU contact buffers for large-scale dance training
        # (high num_envs and optional self-collision can overflow default patch buffers).
        self.sim.physics.gpu_max_rigid_patch_count = 2**20
        self.sim.physics.gpu_max_rigid_contact_count = 2**24
        self.sim.physics_material = self.scene.terrain.physics_material
        # Window length must match the reference buffer window seconds.
        self.episode_length_s = DEFAULT_WINDOW_SECONDS
        if self.scene.robot.spawn is not None and self.scene.robot.spawn.articulation_props is not None:
            self.scene.robot.spawn.articulation_props.fix_root_link = False


@configclass
class G1VmdTrainC1EnvCfg(G1VmdTrainBaseEnvCfg):
    """C1 (floating root) residual dance tracking env.

    Root link is freed; legs learn a residual around the H5 reference while
    arms+waist follow the reference open-loop. Adds ``alive`` reward, fall-height
    and bad-orientation terminations so the policy learns balance while tracking.

    C1 overrides base action scale and smoothness reward weights (see module
    constants ``C1_ACTION_*``). Legs keep full reset/obs noise; arms/waist noise
    is disabled (see ``C1_*_NOISE_*`` in ``joint_groups``).
    """

    scene: G1VmdTrainSceneCfg = G1VmdTrainSceneCfg(num_envs=DEFAULT_TRAIN_ENVS, env_spacing=2.5)
    actions: C1ActionsCfg = C1ActionsCfg()
    events: C1EventCfg = C1EventCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = C1_TRAIN_SEGMENT_SECONDS
        policy_body_cfg = SceneEntityCfg("robot", joint_names=G1_POLICY_BODY_JOINT_EXPR)
        # Legs keep scaled obs noise; arms/waist get none (see joint_groups). Hands excluded.
        self.observations.policy.joint_pos = ObsTerm(
            func=mdp.joint_pos_rel_group_noise,
            noise=None,
            params={
                "pos_noise": C1_JOINT_POS_OBS_NOISE,
                "joint_noise_scale_by_expr": C1_OBS_NOISE_SCALE_BY_EXPR,
                "asset_cfg": policy_body_cfg,
            },
        )
        self.observations.policy.joint_vel = ObsTerm(
            func=mdp.joint_vel_rel_group_noise,
            noise=None,
            params={
                "vel_noise": C1_JOINT_VEL_OBS_NOISE,
                "joint_noise_scale_by_expr": C1_OBS_NOISE_SCALE_BY_EXPR,
                "asset_cfg": policy_body_cfg,
            },
        )
        self.observations.policy.ref_joint_pos = ObsTerm(
            func=mdp.ref_joint_pos_rel,
            params={
                "h5_path": DEFAULT_DANCE_H5,
                "window_seconds": DEFAULT_WINDOW_SECONDS,
                "asset_cfg": policy_body_cfg,
            },
        )
        self.observations.policy.ref_joint_pos_next = ObsTerm(
            func=mdp.ref_joint_pos_rel_next,
            params={
                "h5_path": DEFAULT_DANCE_H5,
                "window_seconds": DEFAULT_WINDOW_SECONDS,
                "lookahead": 1,
                "asset_cfg": policy_body_cfg,
            },
        )
        # Free the root link.
        if self.scene.robot.spawn is not None and self.scene.robot.spawn.articulation_props is not None:
            self.scene.robot.spawn.articulation_props.fix_root_link = False

        # C1 shaping: lower alive bonus + explicit non-timeout termination penalty.


        self.rewards.alive = RewTerm(func=mdp.is_alive, weight=C1_ALIVE_WEIGHT)
        self.rewards.terminated_penalty = RewTerm(
            func=mdp.is_terminated_term, weight=C1_TERMINATED_PENALTY_WEIGHT
        )
        self.rewards.root_yaw_tracking = RewTerm(
            func=mdp.root_yaw_tracking_exp,
            weight=C1_ROOT_YAW_TRACK_WEIGHT,
            params={
                "h5_path": DEFAULT_DANCE_H5,
                "window_seconds": DEFAULT_WINDOW_SECONDS,
                "sigma": C1_ROOT_YAW_TRACK_SIGMA,
            },
        )
        self.rewards.root_xy_tracking = RewTerm(
            func=mdp.root_xy_tracking_exp,
            weight=C1_ROOT_XY_TRACK_WEIGHT,
            params={
                "h5_path": DEFAULT_DANCE_H5,
                "window_seconds": DEFAULT_WINDOW_SECONDS,
                "sigma": C1_ROOT_XY_TRACK_SIGMA,
            },
        )
        self.rewards.root_z_tracking = RewTerm(
            func=mdp.root_z_tracking_exp,
            weight=C1_ROOT_Z_TRACK_WEIGHT,
            params={
                "h5_path": DEFAULT_DANCE_H5,
                "window_seconds": DEFAULT_WINDOW_SECONDS,
                "sigma": C1_ROOT_Z_TRACK_SIGMA,
            },
        )

        # Fall + bad orientation terminations (relaxed for exaggerated dance poses).
        self.terminations.time_out = DoneTerm(func=mdp.random_episode_time_out, time_out=True)
        self.terminations.fall_height = DoneTerm(
            func=mdp.root_height_below_minimum,
            params={"minimum_height": C1_FALL_MINIMUM_HEIGHT, "asset_cfg": SceneEntityCfg("robot")},
        )
        self.terminations.bad_orientation = DoneTerm(
            func=mdp.bad_orientation,
            params={"limit_angle": C1_BAD_ORIENTATION_LIMIT_ANGLE, "asset_cfg": SceneEntityCfg("robot")},
        )

        # C1 smoothness reward overrides (action scale lives in C1ActionsCfg).
        self.rewards.action_rate.weight = C1_ACTION_RATE_L2_WEIGHT
        self.rewards.action_l2.weight = C1_ACTION_L2_WEIGHT

        self.rewards.joint_pos_tracking.weight = C1_RESIDUAL_JOINT_TRACK_WEIGHT
        self.rewards.joint_pos_tracking.params["sigma"] = C1_RESIDUAL_JOINT_TRACK_SIGMA
        self.rewards.joint_pos_tracking.params["joint_weight_default"] = 0.0
        self.rewards.joint_pos_tracking.params["joint_weight_by_expr"] = {
            "waist_.*_joint": C1_TRACKING_LOWER_BODY_WEIGHT,
            ".*_hip_.*_joint": C1_TRACKING_LOWER_BODY_WEIGHT,
            ".*_hip_yaw_joint": C1_TRACKING_HIP_YAW_WEIGHT,
            ".*_knee_joint": C1_TRACKING_LOWER_BODY_WEIGHT,
            ".*_ankle_.*_joint": C1_TRACKING_ANKLE_WEIGHT,
        }


@configclass
class G1VmdTrainC2EnvCfg(G1VmdTrainC1EnvCfg):
    """C2 full-window dance tracking with stronger root tracking and end hold."""

    def __post_init__(self) -> None:
        super().__post_init__()
        # C2: always reset from frame 0 and run full window to end.
        self.episode_length_s = DEFAULT_WINDOW_SECONDS
        evt = self.events.reset_robot_joints
        evt.params["random_start"] = False
        evt.params["segment_seconds"] = DEFAULT_WINDOW_SECONDS
        # C2: keep training for extra hold time after reaching the last motion frame.
        self.terminations.time_out = DoneTerm(
            func=mdp.motion_end_with_hold_time_out,
            params={
                "h5_path": DEFAULT_DANCE_H5,
                "window_seconds": DEFAULT_WINDOW_SECONDS,
                "hold_seconds": C2_END_HOLD_SECONDS,
                "asset_name": "robot",
            },
            time_out=True,
        )
        # C2: increase root tracking priorities.
        self.rewards.alive.weight = C2_ALIVE_WEIGHT
        # C2: explicit failure penalties to push convergence toward timeout completion.
        self.rewards.terminated_penalty.weight = C2_TERMINATED_PENALTY_WEIGHT
