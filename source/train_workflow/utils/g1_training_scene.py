"""Build large G1 training scenes with native PhysX environment filtering."""

from importlib import import_module

from source.pmx_prototype.training.ppo_defaults import (
    DEFAULT_TRAIN_ENVS,
    DEFAULT_ROLLOUT_STEPS,
    G1_DANCE_MINI_BATCHES,
    G1_DANCE_TRAIN_ENVS,
    G1_DANCE_ROLLOUT_STEPS,
    REFERENCE_MINI_BATCH_SAMPLES,
    default_mini_batches,
)

MIN_ENVS_FOR_NATIVE_FILTERING = 8_192


def g1_mini_batches(num_envs, rollout_steps):
    if (num_envs, rollout_steps) == (G1_DANCE_TRAIN_ENVS, G1_DANCE_ROLLOUT_STEPS):
        return G1_DANCE_MINI_BATCHES
    if num_envs >= DEFAULT_TRAIN_ENVS and rollout_steps > DEFAULT_ROLLOUT_STEPS:
        # The conditional actor and critic coexist with the PhysX scene on the GPU.
        batches, remainder = divmod(num_envs * rollout_steps, REFERENCE_MINI_BATCH_SAMPLES // 2)
        if remainder == 0:
            return batches
    return default_mini_batches(num_envs, rollout_steps)


def make_g1_training_env(task, cfg, **kwargs):
    import gymnasium as gym

    scene = cfg.scene
    if (scene.num_envs < MIN_ENVS_FOR_NATIVE_FILTERING or not str(cfg.sim.device).startswith("cuda")
            or not scene.replicate_physics or not scene.filter_collisions):
        return gym.make(task, cfg=cfg, **kwargs)

    import omni.physx as physx
    from isaaclab.sim.utils.stage import get_current_stage_id

    cloner = import_module("isaaclab_physx.cloner.replicate")
    get_replication = cloner.get_physx_replicator_interface
    get_simulation = physx.get_physx_simulation_interface
    get_physics = physx.get_physx_interface
    replication = get_replication()
    simulation = get_simulation()
    physics = get_physics()
    registered_stages = set()
    attached_stage = None

    class TrainingReplicator:
        def register_replicator(self, stage_id, *callbacks):
            replication.register_replicator(stage_id, *callbacks)
            registered_stages.add(stage_id)

        def replicate(self, stage_id, source, replicas, **options):
            options["useEnvIds"] = True
            return replication.replicate(stage_id, source, replicas, **options)

        def unregister_replicator(self, stage_id):
            # Keep the clone definition available throughout the startup sequence.
            pass

    class TrainingSimulation:
        def __getattr__(self, name):
            return getattr(simulation, name)

        def attach_stage(self, stage_id):
            nonlocal attached_stage
            result = simulation.attach_stage(stage_id)
            attached_stage = stage_id if result else None
            return result

    class TrainingPhysics:
        def __getattr__(self, name):
            return getattr(physics, name)

        def force_load_physics_from_usd(self):
            # GPU attach already populates the stage from the replication plan.
            if attached_stage is None or attached_stage != get_current_stage_id():
                physics.force_load_physics_from_usd()

    replica = TrainingReplicator()
    attached_simulation = TrainingSimulation()
    attached_physics = TrainingPhysics()
    aggregate_capacity = cfg.sim.physics.gpu_found_lost_aggregate_pairs_capacity
    try:
        cloner.get_physx_replicator_interface = lambda: replica
        physx.get_physx_simulation_interface = lambda: attached_simulation
        physx.get_physx_interface = lambda: attached_physics
        scene.filter_collisions = False
        # Environment IDs filter cross-environment pairs before they enter the pair buffer.
        cfg.sim.physics.gpu_found_lost_aggregate_pairs_capacity = min(aggregate_capacity, 2**22)
        return gym.make(task, cfg=cfg, **kwargs)
    except Exception:
        cfg.sim.physics.gpu_found_lost_aggregate_pairs_capacity = aggregate_capacity
        raise
    finally:
        scene.filter_collisions = True
        cloner.get_physx_replicator_interface = get_replication
        physx.get_physx_simulation_interface = get_simulation
        physx.get_physx_interface = get_physics
        for stage_id in registered_stages:
            replication.unregister_replicator(stage_id)
