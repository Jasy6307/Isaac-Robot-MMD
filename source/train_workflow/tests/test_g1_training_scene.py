"""Exercise the large training scene's startup scope without starting Kit."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from source.train_workflow.utils import g1_training_scene


class G1TrainingSceneTests(unittest.TestCase):
    def test_minibatches_keep_large_updates_within_the_training_budget(self):
        self.assertEqual(g1_training_scene.g1_mini_batches(24576, 24), 6)
        self.assertEqual(g1_training_scene.g1_mini_batches(24576, 48), 24)
        self.assertEqual(g1_training_scene.g1_mini_batches(8192, 48), 4)

    def test_small_scene_uses_standard_factory(self):
        cfg = SimpleNamespace(scene=SimpleNamespace(num_envs=8192))
        gym = SimpleNamespace(make=Mock())
        with patch.dict("sys.modules", {"gymnasium": gym}):
            self.assertIs(g1_training_scene.make_g1_training_env("dance", cfg), gym.make.return_value)
        gym.make.assert_called_once_with("dance", cfg=cfg)

    def test_large_scene_restores_interfaces_after_failed_startup(self):
        scene = SimpleNamespace(num_envs=24576, replicate_physics=True, filter_collisions=True)
        capacities = SimpleNamespace(gpu_found_lost_aggregate_pairs_capacity=2**25)
        cfg = SimpleNamespace(scene=scene, sim=SimpleNamespace(device="cuda:0", physics=capacities))
        replicate = Mock()
        physics = Mock()
        simulation = Mock()
        simulation.attach_stage.return_value = True
        get_replication = Mock(return_value=replicate)
        get_simulation = Mock(return_value=simulation)
        get_physics = Mock(return_value=physics)
        cloner = SimpleNamespace(get_physx_replicator_interface=get_replication)
        physx = SimpleNamespace(get_physx_simulation_interface=get_simulation, get_physx_interface=get_physics)
        current_stage_id = Mock(return_value=17)

        def run_factory(task, *, cfg):
            self.assertFalse(cfg.scene.filter_collisions)
            self.assertEqual(cfg.sim.physics.gpu_found_lost_aggregate_pairs_capacity, 2**22)
            scoped = cloner.get_physx_replicator_interface()
            scoped.register_replicator(17, "attach", "finish", "rename")
            scoped.replicate(17, "/World/envs/env_0", 24575, useEnvIds=False)
            scoped.unregister_replicator(17)
            replicate.unregister_replicator.assert_not_called()
            tested_physics = physx.get_physx_interface()
            tested_physics.force_load_physics_from_usd()
            physics.force_load_physics_from_usd.assert_called_once()
            physx.get_physx_simulation_interface().attach_stage(17)
            tested_physics.force_load_physics_from_usd()
            physics.force_load_physics_from_usd.assert_called_once()
            raise RuntimeError("startup failed")

        modules = {
            "gymnasium": SimpleNamespace(make=run_factory),
            "omni": SimpleNamespace(physx=physx),
            "omni.physx": physx,
            "isaaclab.sim.utils.stage": SimpleNamespace(get_current_stage_id=current_stage_id),
        }
        with patch.dict("sys.modules", modules), patch.object(g1_training_scene, "import_module", return_value=cloner):
            with self.assertRaisesRegex(RuntimeError, "startup failed"):
                g1_training_scene.make_g1_training_env("dance", cfg)
        self.assertTrue(scene.filter_collisions)
        self.assertEqual(capacities.gpu_found_lost_aggregate_pairs_capacity, 2**25)
        self.assertIs(cloner.get_physx_replicator_interface, get_replication)
        self.assertIs(physx.get_physx_simulation_interface, get_simulation)
        self.assertIs(physx.get_physx_interface, get_physics)
        replicate.replicate.assert_called_once_with(17, "/World/envs/env_0", 24575, useEnvIds=True)
        replicate.unregister_replicator.assert_called_once_with(17)


if __name__ == "__main__":
    unittest.main()
