"""Physical impulses and held drag forces for interactive policy inspection."""

from contextlib import contextmanager
import math
import random

PUSH_DELTA_SPEED_MIN = .50
PUSH_DELTA_SPEED_MAX = .55
MANUAL_PUSH_MIN = .05
MANUAL_PUSH_MAX = 1.25
DRAG_MAX_ACCELERATION = 12.


def _check_target(env, actor):
    if not env.evaluation:
        raise ValueError('Character pushes are for evaluation only')
    if not 0 <= actor < env.num_envs:
        raise ValueError('Invalid push actor')


def _heading(env, actor):
    x, y, z, w = env.root[actor, 3:7].tolist()
    forward_x = 2 * (z*w - x*y)
    forward_y = 2 * (x*x + z*z) - 1
    return math.atan2(forward_y, forward_x) if math.hypot(forward_x, forward_y) > 1e-6 else -math.pi/2


def _prepare_force(env, actor, magnitude, angle, heading):
    import torch

    if not math.isfinite(angle):
        raise ValueError('Push direction must be finite')
    if not math.isfinite(magnitude) or magnitude <= 0:
        raise ValueError('Push requires finite positive force')
    link = env.links.index('waist_pitch') if 'waist_pitch' in env.links else env.pelvis_id
    force = [magnitude * math.cos(angle), magnitude * math.sin(angle), 0.]
    forces = torch.zeros((env.num_envs, env.robot.max_links, 3), device=env.device)
    forces[actor, link] = torch.tensor(force, device=env.device)
    ids = env.ids[actor:actor + 1]

    def apply():
        env.robot.apply_forces_and_torques_at_position(forces, None, None, ids, True)

    reading = dict(actor=actor, link=env.links[link], origin=env.poses[actor, link, :3].tolist(), force=force,
                   relative_angle_degrees=math.remainder(math.degrees(angle-heading), 360.))
    return apply, reading


def push_character(env, actor=0, *, rng=None, delta_speed=None, angle_degrees=None, world_angle_degrees=None):
    """Apply one world-horizontal impulse, with a mass-scaled velocity increment."""
    _check_target(env, actor)
    rng = rng if rng is not None else random.SystemRandom()
    heading = _heading(env, actor)
    if world_angle_degrees is not None:
        angle = math.radians(float(world_angle_degrees))
    elif angle_degrees is None:
        angle = rng.uniform(-math.pi, math.pi)
    else:
        angle_degrees = float(angle_degrees)
        angle = heading + math.radians(angle_degrees)
    delta_speed = (rng.uniform(PUSH_DELTA_SPEED_MIN, PUSH_DELTA_SPEED_MAX)
                   if delta_speed is None else float(delta_speed))
    if not MANUAL_PUSH_MIN <= delta_speed <= MANUAL_PUSH_MAX:
        raise ValueError('Push strength is outside the supported interval')
    mass = float(env.robot.get_masses()[actor].sum().item())
    physics_hz = float(env.cfg['physics_hz'])
    apply, reading = _prepare_force(env, actor, mass * delta_speed * physics_hz, angle, heading)
    apply()
    return dict(reading, impulse_ns=mass * delta_speed, delta_speed=delta_speed,
                angle_degrees=angle_degrees, duration_seconds=1. / physics_hz)


@contextmanager
def apply_drag_during_step(env, request, actor=0):
    """Install a held force for exactly the substeps of this control request."""
    if request is None:
        yield None
        return
    _check_target(env, actor)
    strength = float(request['strength'])
    if not 0. < strength <= 1.:
        raise ValueError('Drag strength must be in (0, 1]')
    angle = math.radians(float(request['world_angle_degrees']))
    mass = float(env.robot.get_masses()[actor].sum().item())
    apply, reading = _prepare_force(env, actor, mass * DRAG_MAX_ACCELERATION * strength, angle, _heading(env, actor))
    reading.update(strength=strength, physics_substeps=0)

    def substep():
        apply()
        reading['physics_substeps'] += 1

    env.unwrapped.manual_drag = substep
    try:
        yield reading
    finally:
        env.unwrapped.manual_drag = None


def apply_requested_push(env, request, actor=0):
    """Accept both the legacy random-push flag and the configured Inspector request."""
    if isinstance(request, dict):
        return push_character(env, actor, delta_speed=request.get('delta_speed'),
                              angle_degrees=request.get('angle_degrees'),
                              world_angle_degrees=request.get('world_angle_degrees'))
    return push_character(env, actor)
