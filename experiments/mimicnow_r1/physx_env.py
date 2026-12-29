"""R1 uses a private V5 task instance. Import after AppLauncher."""
import torch
from official_base import H5, LIMIT, load_base

WINDOW = 15.5
HOLD = 2.
BACKEND = "r1-physx-g1plus-50hz-v1"


def apply_mimicnow_pd(robot):
    import re
    import sys
    from official_base import O
    sys.path.insert(0, str(O))
    from mimicnow import robot as bot
    gains = {}
    for group in ("legs", "feet", "waist", "arms"):
        actuator = robot.actuators[group]
        kp, kd = {}, {}
        for name in bot.G1_JOINT_NAMES:
            if not any(re.fullmatch(expr, name) for expr in actuator.joint_names_expr):
                continue
            if name in gains:
                raise ValueError(f"Duplicate PD mapping: {name}")
            official = bot.G1_CFG.actuators[name.removesuffix("_joint")]
            kp[name], kd[name] = official.stiffness, official.damping
            gains[name] = dict(group=group, kp=kp[name], kd=kd[name])
        if not kp:
            raise ValueError(f"Empty PD group: {group}")
        robot.actuators[group] = actuator.replace(stiffness=kp, damping=kd)
    if len(gains) != 29:
        raise ValueError(set(bot.G1_JOINT_NAMES) - gains.keys())
    return gains


def xy_cost(env):
    from source.my_task.mdp.observations import root_xy_error
    # RewardManager runs before auto-reset, including terminal transitions.
    env._r1_xy = root_xy_error(env, str(H5), WINDOW).norm(dim=1)
    return env._r1_xy


def hold_cost(env):
    from source.my_task.motion_reference import motion_steps
    data = env.scene["robot"].data
    env._r1_speed = data.root_lin_vel_w.torch[:, :2].norm(dim=1)
    yaw_rate = data.root_ang_vel_w.torch[:, 2].abs()
    holding = motion_steps(env) > round(WINDOW / env.step_dt)
    return holding * (env._r1_xy + .6 * env._r1_speed + .1 * yaw_rate)


def configure_actions(cfg):
    a = cfg.actions.joint_pos
    a.motion_h5_path, a.motion_window_seconds = str(H5), WINDOW
    a.use_reference_residual = a.use_default_offset = a.track_root_reference = False
    a.frozen_joint_name_expr = []
    a.residual_joint_name_expr = []
    a.scale, a.offset, a.clip = 1., 0., None


def create(args, folder):
    import source.my_task  # registers the existing V5 environment
    from isaaclab.managers import RewardTermCfg
    from isaaclab_physx.physics import PhysxCfg
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from source.my_task.robots.actuator_pd import apply_pd_profile_to_scene_robot
    from source.my_task.robots.dance_body import configure_dance_body
    from source.train_workflow.task_ids import G1_TRAIN_TASK_ID
    from source.train_workflow.utils.auto_jump_training import prepare_auto_config, AutoJumpController
    from source.train_workflow.utils.g1_training_scene import make_g1_training_env

    cfg = parse_env_cfg(G1_TRAIN_TASK_ID, device=args.device, num_envs=args.envs)
    if not isinstance(cfg.sim.physics, PhysxCfg) or not cfg.sim.device.startswith("cuda:"):
        raise RuntimeError("R1 requires GPU PhysX")
    cfg.sim.dt, cfg.decimation, cfg.seed = .005, 4, args.seed
    cfg.log_dir = str(folder)
    cfg.export_io_descriptors = False
    cfg.io_descriptors_output_dir = str(folder)
    cfg.scene.robot = apply_pd_profile_to_scene_robot(cfg.scene.robot, "deploy", o6_hands=True)
    if args.dynamics == "official":
        from official_dynamics import configure
        configure(cfg)
    else:
        configure_dance_body(cfg, "g1plus")
    if args.dynamics == "g1plus" and args.pd == "mimicnow":
        import json
        gains = apply_mimicnow_pd(cfg.scene.robot)
        (folder / "pd.json").write_text(json.dumps(gains, indent=2))
    cfg.scene.robot.spawn.articulation_props.enabled_self_collisions = True
    for group in (cfg.observations.policy, cfg.rewards, cfg.events, cfg.terminations):
        for name in dir(group):
            params = getattr(getattr(group, name), "params", None)
            if isinstance(params, dict):
                if "h5_path" in params:
                    params["h5_path"] = str(H5)
                if "window_seconds" in params:
                    params["window_seconds"] = WINDOW
    configure_actions(cfg)
    cfg.rewards.r1_xy = RewardTermCfg(func=xy_cost, weight=-12.)
    cfg.rewards.r1_hold = RewardTermCfg(func=hold_cost, weight=-12.)
    # Keep the same offline H5 contact labels and acceptance profile as both
    # G1+ controls. V5's visual-mesh analyzer cannot parse the official USD.
    if args.dynamics == "official":
        from source.my_task.robots.dance_body import G1_PLUS_DANCE_USD
        runtime_robot = cfg.scene.robot
        cfg.scene.robot = runtime_robot.replace(
            spawn=runtime_robot.spawn.replace(usd_path=str(G1_PLUS_DANCE_USD)))
        try:
            report = prepare_auto_config(cfg, str(H5), WINDOW, hold_seconds=HOLD)
        finally:
            cfg.scene.robot = runtime_robot
        report["simulation_usd"] = runtime_robot.spawn.usd_path
    else:
        report = prepare_auto_config(cfg, str(H5), WINDOW, hold_seconds=HOLD)
    report.update(robot_variant=args.dynamics, curriculum_mode="fixed_budget")
    gym = make_g1_training_env(G1_TRAIN_TASK_ID, cfg, render_mode=None)
    try:
        raw = gym.unwrapped
        if torch.device(raw.device).type != "cuda" or abs(raw.step_dt - .02) > 1e-8:
            raise RuntimeError("Unexpected simulation device or control rate")
        ctrl = AutoJumpController(raw, report, folder)
        raw._auto_jump_controller = ctrl
        ctrl.configure(1.)  # full clip from frame zero, including the hold
        wrapper = PhysxIris(gym, ctrl)
        if getattr(args, "dual", False):
            wrapper.dual = True
            wrapper.hold_index = raw.reward_manager.active_terms.index("r1_hold")
            wrapper.get_observations()
        if args.dynamics == "official":
            from official_dynamics import audit
            audit(wrapper.robot, folder)
        return wrapper
    except BaseException:
        gym.close()
        raise


def joint_maps(sdk, robot, actions):
    if len(set(sdk)) != 29 or len(actions) != 29 or set(actions) != set(sdk):
        raise ValueError(f"Expected exactly the 29 MimicNow joints, got {actions}")
    return [robot.index(j) for j in sdk], [sdk.index(j) for j in actions]


def targets(default, scale, base, latent, order):
    delta = LIMIT * latent.tanh()
    applied = base + delta / scale
    return (default + scale * applied)[:, order], applied, delta


def update_history(history, obs, fresh):
    new = obs[:, None]
    return torch.where(fresh[:, None, None], new, torch.cat((history[:, 1:], new), dim=1))


class PhysxIris:
    def __init__(self, gym, ctrl):
        self.gym, self.ctrl = gym, ctrl
        env = self.raw = gym.unwrapped
        self.device = env.device
        self.pi, self.mdp, names, self.scale, self.k, h, width = load_base(self.device)
        self.robot = env.scene["robot"]
        term = env.action_manager.get_term("joint_pos")
        read, write = joint_maps(names, list(self.robot.joint_names), list(term._joint_names))
        self.read, self.write = [torch.tensor(x, device=self.device) for x in (read, write)]
        self.feet = [list(self.robot.body_names).index(s + "_ankle_roll_link") for s in ("left","right")]
        n = env.num_envs
        self.history = torch.zeros(n, h, width, device=self.device)
        self.prev = torch.zeros(n, 29, device=self.device)
        self.delta = torch.zeros_like(self.prev)
        self.xi = torch.zeros(n, 33, device=self.device)
        self.reset()
        self.preflight()

    @torch.no_grad()
    def check_reference(self, buf, anchor):
        from mimicnow.rotations import quat_to_mat
        from source.sim_compat import xyzw_to_wxyz
        ref = self.mdp.motion
        t = torch.arange(len(ref.states), device=self.device)
        rotation = quat_to_mat(buf.root_quat_wxyz(t)) @ quat_to_mat(xyzw_to_wxyz(anchor[3:7]))
        # Allow nlerp vs slerp differences for the root rotation.
        for key, actual, expected, tol in (
            ("joint", buf.q_ref_abs(t)[:, self.read], ref.q, 1e-4),
            ("position", buf.root_pos_delta(t) + anchor[:3], ref.root_p, 1e-4),
            ("rotation", rotation, ref.root_R, 1e-3),
        ):
            if not torch.allclose(actual, expected, atol=tol, rtol=0):
                raise ValueError(f"V5/MimicNow {key} references disagree")

    @torch.no_grad()
    def preflight(self):
        from source.my_task.motion_reference import get_or_create_motion_buffer
        from source.my_task.mdp.jump import ground_forces
        self.check_reference(get_or_create_motion_buffer(self.raw, str(H5), WINDOW),
                             self.robot.data.default_root_state.torch[0])
        # V5's raw zero action would command straight joints in this adapter.
        # Use zero correction on top of the frozen policy instead.
        maximum = torch.zeros(2, device=self.device)
        for _ in range(8):
            self.step(torch.zeros_like(self.prev))
            maximum = torch.maximum(maximum, ground_forces(self.raw).amax(dim=0))
        if not (maximum > 5.).all() or not torch.isfinite(self.obs).all():
            raise RuntimeError(f"R1 contact/observation preflight failed: {maximum.tolist()}")
        self.reset()

    def reset(self):
        self.raw.reset()
        return self.get_observations()

    def get_observations(self):
        # V5 validation already reset the simulator. Reset policy memory only.
        self.prev = torch.zeros_like(self.prev)
        self.delta = torch.zeros_like(self.prev)
        return self.observe(torch.ones(len(self.prev), dtype=torch.bool, device=self.device))

    @torch.no_grad()
    def observe(self, fresh):
        from mimicnow.rotations import quat_to_mat, yaw_mat
        from source.sim_compat import xyzw_to_wxyz
        from source.my_task.motion_reference import motion_steps
        from source.my_task.mdp.observations import root_xy_error
        from source.my_task.mdp.jump import full_step_ground_contacts
        d = self.robot.data
        pose = d.root_link_pose_w.torch
        R = quat_to_mat(xyzw_to_wxyz(pose[:, 3:7]))
        v = d.root_lin_vel_w.torch
        state = (pose[:, :3], R, v, d.root_ang_vel_w.torch,
                 d.joint_pos.torch[:, self.read], d.joint_vel.torch[:, self.read])
        ref = self.mdp.motion
        f = motion_steps(self.raw).clamp(0, len(ref.states)-1)
        o = self.mdp.obs(state, self.prev, self.xi, f)
        self.history = update_history(self.history, o, fresh)
        self.base = self.pi(self.history, ref.goal(f, self.k))
        local = yaw_mat(R).transpose(1, 2)
        # V5 subtracts each clone's spawn origin and the robot's root anchor.
        error = -root_xy_error(self.raw, str(H5), WINDOW)
        xy = (local[:, :2, :2] @ error.unsqueeze(-1)).squeeze(-1)
        velocity = (local @ (ref.root_v[f] - v).unsqueeze(-1))[:, :2, 0]
        heading = (local @ yaw_mat(ref.root_R[f]))[:, :2, 0]
        contact = full_step_ground_contacts(self.raw) & ~fresh[:, None]
        speed = d.body_link_lin_vel_w.torch[:, self.feet, :2].norm(dim=-1) * contact
        self.obs = torch.cat((xy, velocity, heading, contact.float(), speed, self.base,
                              self.delta/LIMIT, self.pi.obs_norm(o).clamp(-6, 6)), dim=1)
        if getattr(self, "dual", False):
            self.obs = torch.cat((self.obs, (f.float()/775).clamp_max(1)[:,None],
                                  (f>=775).float()[:,None]),1)
        return self.obs

    # The V5 probe retains inference tensors in its flight/contact caches.
    # Keep simulation steps in the same mode. PPO stacks samples outside it.
    @torch.inference_mode()
    def step(self, latent):
        from source.sim_compat import as_torch
        command, applied, delta = targets(self.mdp.default_q, self.scale, self.base, latent, self.write)
        penalty = .1 * (delta/LIMIT).square().mean(1) + .2 * ((delta-self.delta)/LIMIT).square().mean(1)
        _, reward, failed, timeout, _ = self.raw.step(command)
        failed = as_torch(failed).bool().clone()
        done = failed | as_torch(timeout).bool()
        reward = as_torch(reward) - self.raw.step_dt * penalty
        self.prev = applied.masked_fill(done[:, None], 0.)
        self.delta = delta.masked_fill(done[:, None], 0.)
        info = dict(xy_m=self.raw._r1_xy, failed=failed)
        if getattr(self, "dual", False):
            from dual import progress
            info["progress"] = progress(self.obs[:,:2].norm(dim=1),self.raw._r1_xy)
            info["hold"] = self.raw.reward_manager._step_reward[:,self.hold_index]*self.raw.step_dt
            reward = reward + info["progress"]
        return self.observe(done), reward, done, info

    def close(self):
        self.gym.close()

