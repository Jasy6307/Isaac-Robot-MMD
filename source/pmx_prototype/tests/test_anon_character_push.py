"""Pushes must be physical, one-shot, and confined to the selected actor."""

import math
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import source_layout
from anon_character_push import apply_drag_during_step, apply_requested_push, push_character
from anon_inspector_controls import InspectorCommands
from anon_inspector_ui import PolicyInspector
from source.pmx_prototype.runtime.anon_push_viewport import drag_force


class CharacterPushTests(unittest.TestCase):
    def test_force_scales_with_mass_and_timestep_and_targets_selected_chest(self):
        for hz in (60, 120):
            robot = SimpleNamespace(max_links=3, get_masses=lambda:torch.tensor([[10., 20., 10.], [5., 10., 5.]]),
                                    apply_forces_and_torques_at_position=Mock())
            env = SimpleNamespace(evaluation=True, num_envs=2, robot=robot, device='cpu',
                                  links=['pelvis','waist_pitch','head'], pelvis_id=0,
                                  ids=torch.arange(2,dtype=torch.int32), cfg=dict(physics_hz=hz),
                                  root=torch.tensor([[0.,0.,0.,0.,0.,0.,1.]]*2), poses=torch.ones(2,3,7))
            state = random.getstate()
            result = push_character(env, 1, rng=random.Random(12))
            self.assertEqual(random.getstate(), state)
            forces, torque, position, ids, world = robot.apply_forces_and_torques_at_position.call_args.args
            self.assertEqual(forces.shape, (2, 3, 3))
            self.assertEqual(torch.count_nonzero(forces[0]), 0)
            self.assertEqual(torch.count_nonzero(forces[1, [0, 2]]), 0)
            self.assertEqual(forces[1, 1, 2], 0)
            self.assertEqual(ids.tolist(), [1])
            self.assertIsNone(torque)
            self.assertIsNone(position)
            self.assertTrue(world)
            self.assertAlmostEqual(float(forces.norm()) / hz / 20, result['delta_speed'], places=5)
            torch.testing.assert_close(torch.tensor(result['force']),forces[1,1])
            self.assertEqual(result['origin'],[1.,1.,1.])
            self.assertEqual(result['duration_seconds'],1/hz)
            self.assertTrue(.50 <= result['delta_speed'] <= .55)

    def test_random_directions_cover_the_circle(self):
        robot = SimpleNamespace(max_links=1, get_masses=lambda:torch.ones(1,1),
                                apply_forces_and_torques_at_position=Mock())
        env = SimpleNamespace(evaluation=True,num_envs=1,robot=robot,device='cpu',
                              links=['pelvis'],pelvis_id=0,ids=torch.tensor([0],dtype=torch.int32),cfg=dict(physics_hz=120),
                              root=torch.tensor([[0.,0.,0.,0.,0.,0.,1.]]),poses=torch.zeros(1,1,7))
        rng = random.Random(5)
        forces = [push_character(env,rng=rng)['force'] for _ in range(50)]
        self.assertEqual({(math.copysign(1,x),math.copysign(1,y)) for x,y,_ in forces},
                         {(-1.,-1.),(-1.,1.),(1.,-1.),(1.,1.)})

    def test_manual_direction_follows_the_character_heading(self):
        robot = SimpleNamespace(max_links=1, get_masses=lambda:torch.full((1,1), 50.),
                                apply_forces_and_torques_at_position=Mock())
        env = SimpleNamespace(evaluation=True, num_envs=1, robot=robot, device='cpu', links=['waist_pitch'],
                              pelvis_id=0, ids=torch.tensor([0]), cfg=dict(physics_hz=120),
                              root=torch.tensor([[0.,0.,0.,0.,0.,math.sqrt(.5),math.sqrt(.5)]]),
                              poses=torch.zeros(1,1,7))
        result = apply_requested_push(env, dict(delta_speed=.8, angle_degrees=-90))
        force = robot.apply_forces_and_torques_at_position.call_args.args[0][0,0]
        torch.testing.assert_close(force,torch.tensor([0.,-4800.,0.]),atol=.002,rtol=0.)
        self.assertEqual(result['impulse_ns'],40.)
        self.assertEqual(result['angle_degrees'],-90)

    def test_held_drag_applies_every_substep_and_clears_at_step_exit(self):
        robot = SimpleNamespace(max_links=1, get_masses=lambda:torch.full((1,1), 50.),
                                apply_forces_and_torques_at_position=Mock())
        lab = SimpleNamespace(manual_drag=None)
        env = SimpleNamespace(evaluation=True,num_envs=1,robot=robot,device='cpu',links=['waist_pitch'],
                              pelvis_id=0,ids=torch.tensor([0]),root=torch.tensor([[0.,0.,0.,0.,0.,0.,1.]]),
                              poses=torch.zeros(1,1,7),unwrapped=lab)
        request = drag_force((200,200),(260,200),500,(1.,0.))
        with apply_drag_during_step(env,request) as reading:
            for _ in range(4):
                lab.manual_drag()
        self.assertEqual(reading['physics_substeps'],4)
        self.assertEqual(reading['relative_angle_degrees'],90.)
        for call in robot.apply_forces_and_torques_at_position.call_args_list:
            torch.testing.assert_close(call.args[0][0,0],torch.tensor([300.,0.,0.]))
        self.assertIsNone(lab.manual_drag)
        with apply_drag_during_step(env,None) as released:
            self.assertIsNone(released)
            self.assertIsNone(lab.manual_drag)
        self.assertEqual(robot.apply_forces_and_torques_at_position.call_count,4)
        self.assertIsNone(drag_force((200,200),(201,199),500,(1.,0.)))

    def test_configured_push_keeps_the_current_manual_command(self):
        inspector = PolicyInspector.__new__(PolicyInspector)
        inspector.controls=InspectorCommands(dict(max_speed=1.2))
        inspector.controls.set_speed(1.2)
        inspector.controls.event('W','KEY_PRESS')
        inspector.playback_frames=None
        settings=dict(delta_speed=.8,angle_degrees=90)
        inspector.push_character(settings)
        with patch('anon_inspector_ui.has_foreground',return_value=True):
            self.assertEqual(inspector.next_request(),dict(command=[1.2,0.,0.],reset=False,push_character=settings))
            self.assertNotIn('push_character',inspector.next_request())
            dragged = drag_force((200,200),(200,140),500,(1.,0.))
            inspector.push_viewport=SimpleNamespace(active_drag=Mock(side_effect=[dragged,dragged,None]))
            inspector.push_character(settings)
            self.assertEqual(inspector.next_request()['push_character'],settings)
            self.assertEqual(inspector.next_request()['drag_force'],dragged)
            self.assertNotIn('drag_force',inspector.next_request())

    def test_push_exits_acceptance_and_is_sent_once_without_automatic_reset(self):
        ui = PolicyInspector.__new__(PolicyInspector)
        ui.controls = InspectorCommands({})
        ui.pending = ''
        ui.playback_frames = iter([([.4,0.,0.], True, 'Acceptance')])
        ui.playback_name = 'Acceptance'
        ui.show_input_controls = Mock()
        ui.refresh_sliders = Mock()
        ui.controls.request_reset()
        ui.push_character()
        self.assertIsNone(ui.playback_frames)
        with patch('anon_inspector_ui.has_foreground', return_value=True):
            self.assertEqual(ui.next_request(), dict(command=[0.,0.,0.],reset=False,push_character=True))
            self.assertEqual(ui.next_request(), dict(command=[0.,0.,0.],reset=False))
        ui.controls.request_push()
        ui.reset()
        self.assertTrue(ui.controls.consume_reset())
        self.assertFalse(ui.controls.consume_push())


if __name__ == '__main__':
    unittest.main()
