"""Deterministic CPU checks. No saved run, trained checkpoint or simulator required."""
from io import BytesIO
import math
import unittest
from unittest.mock import patch

import torch

from src import balance432
from src.balance432 import DEBUG, Feedback, Mechanics
from src.u41 import Actor, NA, obs
from src.u43 import U43, prepare
from src.u432 import TWIST, UPPER, U431, U432, guard


GAINS = (1.3, 1.6, .031, .48)
BOTH, LEFT, RIGHT, AIR = (1, 1), (1, 0), (0, 1), (0, 0)


def clip():
    x = torch.zeros(24, 80)
    x[:, 2] = .92
    x[:, [3, 7, 11]] = 1.
    return x


def policy(cls, **kwargs):
    # Exercise the actual checkpoint reader without touching any run directories.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(432)
        data = BytesIO()
        torch.save(dict(schema='u43.1', nobs=283, model=Actor(283).state_dict()), data)
        data.seek(0)
        return cls(data, 'cpu', **kwargs)


def bind(net, ref, clock):
    # The public wrapper selects its gains at construction, not during the rollout.
    with patch.object(balance432, 'DEFAULT', GAINS):
        return net.bind(ref, clock)


class GuardTests(unittest.TestCase):
    def test_forearm_threshold_and_both_signs(self):
        self.assertEqual(TWIST, (15, 28))
        for j in (15, 28):
            for sign in (-1, 1):
                x = clip().double()
                x[:, 49 + j] = 5.  # Angular velocity cannot open the gate.
                x[:, 18 + 14] = .8
                self.assertFalse(guard(x))
                for degrees, active in [(.9999, False), (1., False), (1.0001, True)]:
                    x[-1, 18+j] = sign * math.radians(degrees)
                    self.assertEqual(guard(x), active)
                    self.assertEqual(guard(x, TWIST), active)

    def test_invalid_input_and_unknown_mask(self):
        bad = clip()
        bad[-1, 1] = float('nan')
        for x in (clip()[0], clip()[:, :-1], bad):
            with self.assertRaises(ValueError):
                guard(x)
        with self.assertRaises(ValueError):
            guard(clip(), (15,))

    def test_native_path_matches_u43_across_steps(self):
        x = clip()
        x[:, 18+11] = .3
        table = torch.from_numpy(prepare(x.numpy())[0])
        clock = torch.zeros(1, dtype=torch.long)
        original = policy(U43).bind(x, clock)
        guarded = [bind(policy(cls), x, clock) for cls in (U431, U432)]
        for i in range(4):
            s, r = table[i:i+1, 80:155], x[i+1:i+2]
            target = original(s, r)
            for actor in guarded:
                self.assertFalse(actor.active)
                self.assertTrue(torch.equal(actor(s, r), target))
                actor.observe(torch.full((1, 4, 2, 3), 100.))
                self.assertIsNone(actor.debug)
            clock.add_(1)

    def test_only_selected_observation_channels_hidden(self):
        upper = (3, 4, *range(11, 18), *range(24, 31))
        self.assertEqual(UPPER, upper)
        x = clip()
        x[:, 18:49] = .012
        x[-1, 18+28] = -.6  # Late twist selects one guard for the complete clip.
        x[:, 49:80] = .25
        pristine = x.clone()
        for narrow, joints in [(True, (15, 28)), (False, upper)]:
            net = policy(U431, narrow=narrow)
            actor = bind(net, x, torch.zeros(1, dtype=torch.long))
            self.assertTrue(actor.active)
            state = actor.table[:1, 80:155].clone()
            state[:, 13:] += .1
            raw = obs(state, actor.table[:1], torch.zeros(1, NA))
            mask = [i+j for i in (13, 44, 90, 121) for j in joints]
            self.assertTrue((raw[:, mask] != 0).all())
            features = []
            hook = net.actor.register_forward_pre_hook(lambda _, inputs: features.append(inputs[0].clone()))
            try:
                command = actor(state, x[1:2])
            finally:
                hook.remove()
            raw[:, mask] = 0.
            self.assertTrue(torch.equal(features[0], raw))
            # The unmasked PD preview for the actual neck and arms is preserved.
            preview = x[1:2, 18:49] + x[1:2, 49:] * net.actor.lead
            self.assertTrue(torch.equal(command[:, upper], preview[:, upper]))
            self.assertTrue(torch.equal(x, pristine))


class FeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Mechanics('cpu')

    def setUp(self):
        self.state = torch.zeros(1, 75)
        self.state[:, 2:4] = torch.tensor([.92, 1.])
        self.plan = torch.zeros(1, 18)
        c, v, *_ = self.m.body(self.state)
        self.plan[:, :3], self.plan[:, 3:6] = c, v
        self.plan[:, 6:9] = torch.tensor([1., 1., .5])
        self.plan[:, 9:] = torch.eye(3).flatten()
        self.cmd = torch.linspace(-.1, .1, 31)[None]

    def run_step(self, curr=BOTH, nxt=BOTH, load=(250., 250.), offset=(.04, -.02),
                 gains=GAINS, controller=None, slip=0.):
        control = controller or Feedback(self.m, torch.tensor([gains]))
        now, goal = self.plan.clone(), self.plan.clone()
        now[:, 6:8], goal[:, 6:8] = torch.tensor(curr), torch.tensor(nxt)
        s = self.state.clone()
        s[:, :2] += torch.tensor(offset)
        s[:, 7] = now[:, 3] = slip
        if load is not None:
            control.observe(torch.tensor([load], dtype=torch.float32))
        command = self.cmd.clone()
        result = control.update(s, now, goal, command)
        self.assertTrue(torch.equal(command, self.cmd))
        return (result - command)[0], dict(zip(DEBUG, control.debug[0].tolist()))

    def test_planned_flight_takeoff_landing_and_changeover(self):
        for now, nxt in [(AIR, AIR), (BOTH, AIR), (LEFT, AIR), (AIR, RIGHT),
                         (AIR, BOTH), (RIGHT, LEFT), (LEFT, RIGHT)]:
            for force in [(400., 0.), (0., 400.)]:
                with self.subTest(now=now, nxt=nxt, force=force):
                    delta, _ = self.run_step(now, nxt, force)
                    self.assertFalse(delta.any())

    def test_no_stale_force_and_no_authority_without_load(self):
        feedback = Feedback(self.m, torch.tensor([GAINS]))
        self.assertFalse(self.run_step(load=None, controller=feedback)[0].any())
        feedback.observe(torch.tensor([[220., 280.]]))
        with self.assertRaises(RuntimeError):
            feedback.observe(torch.tensor([[100., 400.]]))
        self.assertTrue(self.run_step(load=None, controller=feedback)[0].any())
        self.assertFalse(self.run_step(load=None, controller=feedback)[0].any())
        for load in [(0., 0.), (2., 3.), (-10., 5.)]:
            self.assertFalse(self.run_step(load=load)[0].any())

    def test_stance_swing_and_loaded_swing(self):
        for side, stance, force in [(0, LEFT, (440., 0.)), (1, RIGHT, (0., 440.))]:
            support = [9+13*side, 10+13*side]
            swing = [6+13*(1-side), 7+13*(1-side)]
            for load, allowed in [(force, support+swing), ((400., 20.), support)]:
                delta, _ = self.run_step(stance, stance, load)
                changed = torch.nonzero(delta).flatten().tolist()
                self.assertEqual(sorted(allowed), changed)
                self.assertGreater(delta[support[0]], 0.)
                self.assertLess(delta[support[1]], 0.)
            for curr, nxt in [(BOTH, stance), (stance, BOTH)]:
                delta, _ = self.run_step(curr, nxt, force)
                self.assertEqual(torch.nonzero(delta).flatten().tolist(), support)

    def test_component_limits_and_zero_gain(self):
        for sign in (1, -1):
            offset = (sign*.5, sign*.4)
            gains = (10., 10., 10., 10.)
            delta, _ = self.run_step(LEFT, LEFT, (500., 0.), offset, gains)
            torch.testing.assert_close(delta[[9, 10, 19, 20]],
                                       sign * torch.tensor([.061, .044, -.05, -.07]))
            delta, dbg = self.run_step(BOTH, BOTH, (250., 250.), offset, gains)
            torch.testing.assert_close(delta[[8, 21]].abs(), torch.full((2,), .045))
            for j, side in [(8, 'left'), (21, 'right')]:
                self.assertAlmostEqual(float(delta[j+1] + .5*delta[j]), dbg['ankle_pitch_'+side], places=6)
                self.assertAlmostEqual(float(delta[j-1]), -.5*float(delta[j]), places=6)
        self.assertFalse(self.run_step(gains=(0., 0., 0., 0.))[0].any())

    def test_deadband_and_slipping_stance(self):
        support = dict(curr=RIGHT, nxt=RIGHT, load=(0., 400.))
        tiny, _ = self.run_step(**support, offset=(.002, -.002))
        self.assertFalse(tiny[[22, 23]].any())
        firm, _ = self.run_step(**support)
        slip, _ = self.run_step(**support, slip=.8)
        self.assertTrue((slip[[22, 23]].abs() < firm[[22, 23]].abs()).all())

    def test_persistent_unloading_and_recovery(self):
        feedback = Feedback(self.m, torch.tensor([GAINS]))
        rows = [self.run_step(load=f, controller=feedback, offset=(0., 0.))
                for f in [(0., 480.), (0., 480.), (240., 240.), (0., 480.)]]
        self.assertEqual([dbg['miss_left'] for _, dbg in rows], [1., 2., 0., 1.])
        self.assertLess(rows[1][0][8], rows[0][0][8])
        self.assertFalse(rows[2][0].any())
        torch.testing.assert_close(rows[3][0], rows[0][0])

    def test_plan_uses_lowest_corner_for_support(self):
        table = torch.from_numpy(prepare(clip().numpy())[0])
        soles = torch.zeros(len(table), 2, 4, 3)
        soles[..., 2] = .03
        soles[:2, 0, 0, 2] = .0049
        soles[1:3, 1, 3, 2] = .0049
        soles[3, :, :, 2] = .005
        plan = self.m.plan(table, soles)
        self.assertTrue(torch.isfinite(plan).all())
        self.assertEqual(plan[:4, 6:8].tolist(), [list(side) for side in (LEFT, BOTH, RIGHT, AIR)])
        self.assertEqual(plan[[0, 2], 8].tolist(), [1., 0.])
        self.assertTrue(.12 <= plan[1, 8] <= .88)

    def test_batched_environments_have_independent_feedback(self):
        params = [(LEFT, (500., 0.)), (RIGHT, (0., 500.)), (BOTH, (0., 500.)), (AIR, (0., 0.))]
        gains = torch.tensor([GAINS] * len(params))
        control = Feedback(self.m, gains)
        individuals = [Feedback(self.m, g[None]) for g in gains]
        plan = self.plan.repeat(len(params), 1)
        plan[:, 6:8] = torch.tensor([p[0] for p in params])
        state = self.state.repeat(len(params), 1)
        state[:, :2] += torch.tensor([.04, -.02])
        for _ in range(3):
            control.observe(torch.tensor([p[1] for p in params]))
            actual = control.update(state, plan, plan, self.cmd.expand(len(params), -1)) - self.cmd
            expected = [self.run_step(side, side, force, controller=unit)[0]
                        for (side, force), unit in zip(params, individuals)]
            torch.testing.assert_close(actual, torch.stack(expected))
            torch.testing.assert_close(control.debug, torch.cat([unit.debug for unit in individuals]))

    def test_contact_protocol_and_rebinding(self):
        x = clip()
        x[-1, 18+15] = .2
        clock = torch.zeros(1, dtype=torch.long)
        net = policy(U432)
        actor = bind(net, x, clock)
        self.assertTrue(actor.active)
        s = self.state.clone()
        s[:, 0] += .04
        contact = torch.full((1, 4, 2, 3), 900.)
        contact[0, :, :, 2] = torch.tensor([[0., 100.], [0., 200.], [0., 300.], [0., 400.]])
        with self.assertRaises(ValueError):
            actor.observe(contact)
        initial = actor(s, x[1:2])
        self.assertFalse(actor.debug[0, :2].any())
        torch.testing.assert_close(initial, bind(policy(U431), x, clock)(s, x[1:2]))
        with self.assertRaises(RuntimeError):
            actor(s, x[1:2])
        with self.assertRaises(ValueError):
            actor.observe(contact[:, :3])
        clock.add_(1)
        actor.observe(contact)
        with self.assertRaises(ValueError):
            actor.observe(contact)
        actor(s, x[2:3])
        self.assertEqual(actor.debug[0, :2].tolist(), [0., 250.])
        self.assertEqual(actor.debug[0, DEBUG.index('miss_left')], 1.)
        actor.observe(contact)
        clock.zero_()
        fresh = bind(net, x, clock)
        self.assertIsNone(fresh.debug)
        self.assertTrue(torch.equal(fresh(s, x[1:2]), initial))
        self.assertFalse(fresh.debug[0, :2].any())
        self.assertEqual(fresh.debug[0, DEBUG.index('miss_left')], 0.)


if __name__ == '__main__':
    unittest.main()
