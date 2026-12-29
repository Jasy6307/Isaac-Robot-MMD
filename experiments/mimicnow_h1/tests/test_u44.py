"""Synthetic CPU checks for U4.4. Run with python -m unittest tests.test_u44."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import numpy as np
import torch

import bank44
import eval44
from src import u44
from src.u41 import Actor, NA, mlp, obs
from src.u43 import prepare


def clip(steps, origin=0.):
    x = np.zeros((steps+61, 80), dtype=np.float32)
    x[:, 0] = origin + np.minimum(np.arange(len(x)), steps) * .002
    x[:, 2] = .93
    x[:, [3, 7, 11]] = 1.
    x[:steps, 12] = .06
    x[:steps, 18+12] = .1
    return x


def checkpoint(obj):
    buf = BytesIO()
    torch.save(obj, buf)
    buf.seek(0)
    return buf


class ModelTests(unittest.TestCase):
    def setUp(self):
        state = torch.get_rng_state()
        self.addCleanup(torch.set_rng_state, state)
        torch.random.default_generator.manual_seed(4401)

    def test_all_sizes_preserve_actor_critic_and_teacher(self):
        old = Actor(283).eval()
        critic = mlp(287, 1).eval()
        x = torch.randn(31, 283)
        v = u44.privileged(x, torch.arange(31))
        self.assertEqual(v.shape, (31, 287))
        self.assertTrue(torch.equal(v[:, :283], x))
        prev, goal = torch.randn(31, NA), torch.randn(31, 80)
        with TemporaryDirectory() as tmp:
            cp, source = Path(tmp)/'parent.pt', Path(tmp)/'source.pt'
            payload = dict(schema='u43.1', nobs=283, model=old.state_dict())
            torch.save(payload, cp)
            torch.save(dict(**payload, critic=critic.state_dict()), source)
            bank44.save(cp.parent/'freeze.json', dict(source=str(source), candidate_sha256=bank44.digest(source)))
            counts = []
            with patch.multiple(u44, CP=cp, HASH=bank44.digest(cp)), torch.no_grad():
                for size in ('S', 'M', 'L'):
                    net, value, teacher = u44.models(size, 'cpu')
                    self.assertFalse(teacher.training)
                    self.assertFalse(any(t.requires_grad for t in teacher.parameters()))
                    self.assertTrue(torch.equal(teacher(x), old(x)))
                    torch.testing.assert_close(net(x), old(x), atol=2.e-6, rtol=1.e-6)
                    torch.testing.assert_close(value(v), critic(v), atol=2.e-6, rtol=1.e-6)
                    torch.testing.assert_close(net.command(net(x), prev, goal),
                                               old.command(old(x), prev, goal), atol=2.e-6, rtol=1.e-6)
                    counts.append(sum(t.numel() for m in (net, value) for t in m.parameters()))
                self.assertLess(counts[0], counts[1])
                self.assertLess(counts[1], counts[2])

    def test_widened_units_receive_gradients(self):
        for size in ('M', 'L'):
            for old, net, width in [(Actor(283).net, u44.Policy(size).net, 283),
                                    (mlp(287, 1), u44.mlp44(287, 1, size), 287)]:
                with self.subTest(size=size, inputs=width):
                    u44.inherit(net, old.state_dict())
                    x = torch.randn(24, width)
                    weight = torch.randn(24, old[-1].out_features)
                    # At transfer the enlarged subnetwork is invisible at the output.
                    edge = old[-1].in_features
                    self.assertFalse(net[-1].weight[:, edge:].any())
                    (net(x)*weight).mean().backward()
                    grad = net[-1].weight.grad[:, edge:]
                    self.assertTrue((grad.abs().sum(0) > 0).all())
                    # Perturb only the new output edges along this first gradient.
                    # A second backward must reach every newly added hidden unit.
                    with torch.no_grad():
                        net[-1].weight[:, edge:].add_(grad, alpha=-.01)
                    net.zero_grad(set_to_none=True)
                    (net(x)*weight).mean().backward()
                    for i in (0, 2, 4):
                        rows = net[i].weight.grad[old[i].out_features:]
                        self.assertTrue(torch.isfinite(rows).all())
                        self.assertTrue((rows.abs().sum(1) > 0).all())

    def test_loader_rejects_wrong_schema_and_parent(self):
        for schema, parent in [('u43.1', u44.HASH), ('u44.1', 'other')]:
            with self.assertRaises((AssertionError, ValueError)):
                u44.U44(checkpoint(dict(schema=schema, parent=parent)), 'cpu')

    def test_binding_tracks_per_environment_previous_action_and_resets(self):
        ref = torch.from_numpy(clip(15))
        table = torch.from_numpy(prepare(ref.numpy())[0])
        for size in ('S', 'M', 'L'):
            policy = u44.Policy(size)
            state = dict(schema='u44.1', parent=u44.HASH, model=policy.state_dict(), size=size)
            loaded = u44.U44(checkpoint(state), 'cpu')
            self.assertFalse(loaded.actor.training)
            frame = torch.tensor([0, 7])
            bound = loaded.bind(ref, frame)
            previous = torch.zeros(2, NA)
            for _ in range(3):
                s, goal = table[frame, 80:155], ref[frame+1]
                expected, previous = policy.command(policy(obs(s, table[frame], previous)), previous, goal)
                actual = bound(s, goal)
                self.assertFalse(actual.requires_grad)
                torch.testing.assert_close(actual, expected)
                frame.add_(1)
            fresh = loaded.bind(ref, frame)
            s, goal = table[frame, 80:155], ref[frame+1]
            zero = torch.zeros_like(previous)
            first = fresh(s, goal)
            torch.testing.assert_close(first, policy.command(policy(obs(s, table[frame], zero)), zero, goal)[0])
            self.assertGreater(float((first - bound(s, goal)).abs().max()), 1.e-7)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.old = torch.arange(87) < 75
        self.foundation = torch.arange(87) < 8
        self.base = torch.linspace(.4, 1., 87)
        self.current = self.base.clone()
        self.current[[3, 20, 80]] = 0.
        self.current[24] = 1.

    def rates(self, method, current=None):
        return u44.sampling(method, self.old, self.base,
                            self.current if current is None else current, self.foundation)

    def test_method_mixtures_and_foundation_quota(self):
        old, new = self.old, ~self.old
        a, b, c, d = [self.rates(m) for m in 'ABCD']
        self.assertFalse(a[old].any())
        torch.testing.assert_close(a[new], torch.full((12,), 1/12))
        hard = (1.05 - self.base)*old
        expected = new.float()*(.50/12) + old.float()*(.30/75) + .15*hard/hard.sum() + self.foundation.float()*(.05/8)
        torch.testing.assert_close(b, expected)
        torch.testing.assert_close(c, b)
        for p in (b, c, d):
            self.assertTrue((p > 0).all())
            self.assertAlmostEqual(float(p[new].sum()), .5, places=6)
            self.assertAlmostEqual(float(p[old].sum()), .5, places=6)

    def test_d_only_redistributes_old_probability_for_degradation(self):
        b, d = self.rates('B'), self.rates('D')
        torch.testing.assert_close(self.rates('D', self.base), b)
        torch.testing.assert_close(self.rates('D', torch.ones_like(self.base)), b)
        severity = torch.zeros_like(self.base)
        severity[:75] = .001
        severity[[3, 20]] += self.base[[3, 20]]
        expected = b - self.old.float()*(.15/75) + .15*severity/severity.sum()
        torch.testing.assert_close(d, expected)
        self.assertGreater(float(d[20]-b[20]), float(d[3]-b[3]))
        self.assertGreater(float(d[3]), float(b[3]))
        torch.testing.assert_close(b[75:], d[75:])

    def test_sampled_coverage_and_repeated_physical_slots(self):
        for method in 'ABCD':
            gen = torch.Generator().manual_seed(4402)
            p = self.rates(method)
            key = torch.multinomial(p, 65536, replacement=True, generator=gen)
            hits = torch.bincount(key, minlength=87)
            self.assertTrue(torch.equal(hits > 0, p > 0))
            self.assertLess(float((hits/hits.sum()-p).abs().max()), .007)
            copies = 1+(5000-1-key)//len(p)
            slot = key + (torch.rand(len(key), generator=gen)*copies).long()*len(p)
            self.assertLess(int(slot.max()), 5000)
            self.assertTrue(torch.equal(slot % len(p), key))


class BankTests(unittest.TestCase):
    def test_input_clip_seal_shape_quality_and_deduplication(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)

            def make(key, x, warnings=()):
                path = folder / (key+'.npz')
                np.savez(path, x=x)
                return (folder, key, dict(name='fixture', steps=4, ref_hash=bank44.digest(path),
                                          original=dict(sha256='shared'), qa=dict(warnings=warnings)), 'new')

            def load(*records):
                with patch.object(bank44, 'records', return_value=records):
                    return bank44.source()

            good = make('good', clip(4))
            arrays, meta = load(good)
            np.testing.assert_array_equal(arrays[0], clip(4))
            self.assertEqual(meta['good']['group'], 'new')
            invalid = clip(4)
            invalid[-1, 3] = np.nan
            for bad in [make('short', clip(3)), make('nonfinite', invalid),
                        make('warning', clip(4), ('qa',))]:
                with self.assertRaises((AssertionError, ValueError)):
                    load(bad)
            with self.assertRaises((AssertionError, ValueError)):
                load(good, make('duplicate', clip(4)))
            np.savez(folder/'good.npz', x=clip(4, .4))
            with self.assertRaises((AssertionError, ValueError)):
                load(good)

    def test_variable_lengths_frame_zero_last_action_and_hold(self):
        refs = [clip(1), clip(12, .3), clip(120, .8)]
        blocks = [bank44.features(x) for x in refs]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/'bank'
            bank44.create(root, blocks)
            bank = bank44.Bank.load(root, 'cpu')
            self.assertEqual(bank.offset.tolist(), [0, 62, 135])
            self.assertEqual(bank.lengths.tolist(), [61, 72, 180])
            self.assertEqual(bank.data.dtype, torch.float32)
            for j, x in enumerate(refs):
                f, feet, brake = prepare(x)
                t = torch.arange(len(x))
                rows = bank(torch.full_like(t, j), t).numpy()
                np.testing.assert_array_equal(rows[:, :80], x)
                np.testing.assert_array_equal(rows[:, :348], f)
                np.testing.assert_array_equal(rows[:, 348:372].reshape(-1, 2, 4, 3), feet)
                np.testing.assert_array_equal(rows[:, 372], brake)
                np.testing.assert_array_equal(rows[-61:, :80], np.repeat(x[-1:], 61, axis=0))
            ids = torch.tensor([2, 0, 1, 2])
            for t in (0, bank.lengths[ids] - 60, bank.lengths[ids]):
                frames = torch.as_tensor(t).expand_as(ids)
                expected = np.stack([blocks[k][i] for k, i in zip(ids.tolist(), frames.tolist())])
                np.testing.assert_array_equal(bank(ids, t).numpy(), expected)
            del bank  # Release the Windows memory map before removing the temporary directory.

    def test_input_rejections_and_digest(self):
        for shape, lengths in [((62, 372), [62]), ((61, 373), [61]), ((62, 373), [63])]:
            with self.assertRaises((AssertionError, ValueError)):
                bank44.Bank(np.zeros(shape, dtype='f'), lengths, 'cpu')
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/'cache'
            bank44.create(root, [bank44.features(clip(3))])
            with self.assertRaises(FileExistsError):
                bank44.create(root, [bank44.features(clip(1))])
            with (root/'packed.npy').open('r+b') as f:
                f.seek(-1, 2)
                value = f.read(1)[0]
                f.seek(-1, 2)
                f.write(bytes([value ^ 1]))
            with self.assertRaises(ValueError):
                bank44.Bank.load(root, 'cpu')

    def test_library_rejects_reordered_or_shifted_boundaries(self):
        refs = [clip(3), clip(8)]
        meta = {'K': dict(steps=3), 'L': dict(steps=8)}
        with TemporaryDirectory() as tmp, patch.object(eval44, 'source', return_value=(refs, meta)):
            folder = Path(tmp)
            bank, _ = eval44.library(None, False, 'cpu', folder)
            del bank
            root = folder/'cache'
            bank44.save(root/'clips.json', dict(reversed(list(meta.items()))))
            with self.assertRaises((AssertionError, ValueError)):
                eval44.library(None, False, 'cpu', folder)
            bank44.save(root/'clips.json', meta)
            info = bank44.read(root/'meta.json')
            info['lengths'] = [65, 68]
            bank44.save(root/'meta.json', info)
            with self.assertRaises((AssertionError, ValueError)):
                eval44.library(None, False, 'cpu', folder)

    def test_reward_uses_the_indexed_sole_targets_and_end_mask(self):
        block = bank44.features(clip(10))
        bank = bank44.Bank(block, [len(block)], 'cpu')
        idx = torch.tensor([9, 10, 11, 69, 70])
        row = bank(torch.zeros_like(idx), idx)
        state = row[:, 80:155].clone()
        state[0, 2] -= .3
        sole = row[:, 348:372].reshape(-1, 2, 4, 3).clone()
        force = torch.full((len(idx), 2), 250.)
        prev = torch.zeros(len(idx), NA)
        near = torch.zeros(len(idx), 2, 4, dtype=torch.bool)

        def measured():
            return u44.rewards(state, row, sole, force, prev, prev, idx,
                               bank.lengths.expand_as(idx), sole.clone(), near)

        reward, reset, contacts = measured()
        self.assertTrue(torch.isfinite(reward).all())
        self.assertEqual(reset.tolist(), [True, False, False, False, True])
        self.assertEqual(contacts.shape, near.shape)
        row[2, 350:360:3] += .15
        modified = measured()[0]
        self.assertLess(modified[2], reward[2])
        self.assertTrue(torch.equal(reward[[0, 1, 3, 4]], modified[[0, 1, 3, 4]]))


class EvaluationTests(unittest.TestCase):
    def test_macro_averages_count_only_positive_drops(self):
        items = dict(a=dict(group='old', pass_rate=.4, steps=2, planned=4),
                     b=dict(group='old', pass_rate=.9, steps=8, planned=8),
                     c=dict(group='new', pass_rate=1., steps=10, planned=10))
        base = dict(a=dict(pass_rate=.8), b=dict(pass_rate=.5))
        out = eval44.groups(items, base)
        self.assertAlmostEqual(out['old'], .65)
        self.assertAlmostEqual(out['old_steps'], .75)
        self.assertAlmostEqual(out['forgot'], .2)
        self.assertEqual(out['lost'], ['a'])
        self.assertEqual(out['new'], 1.)
        self.assertNotIn('blind', out)

    def test_rollout_stops_and_variable_endpoints(self):
        # Inject measured states instead of simulating physics. Five environments
        # leave one unpaired slot, which must not bias either two-replicate score.
        blocks = [bank44.features(clip(3)), bank44.features(clip(15))]
        bank = bank44.Bank(np.concatenate(blocks), [63+1, 75+1], 'cpu')
        meta = dict(a=dict(group='old', name='short'), b=dict(group='new', name='long'))

        class Env:
            device, count = 'cpu', 5
            key = torch.arange(5) % 2

            def reset(self, states):
                self.t = 0
                self.current = states

            def state(self):
                return self.current

            def advance(self, cmd):
                self.t += 1
                i = bank.lengths[self.key].clamp_max(self.t)
                measured = bank(self.key, i)[:, 80:155].clone()
                measured[4, 2] = 0.  # Unpaired slot always fails.
                if self.t == 3:
                    measured[0, 2] = .2
                if self.t > 3:
                    measured[0, 0] += 10.  # Never counted after termination.
                if self.t > 63:
                    measured[2, 2] = .2  # Short clip has already finished.
                if self.t > 15:
                    measured[1, 7] = .08  # Completes but fails the final hold.
                return measured, None, torch.zeros(self.count, 2)

        class Passthrough:
            def __call__(self, observation):
                return torch.zeros(len(observation), NA)

            def command(self, value, previous, goal):
                return goal[:, 18:49], value

        env = Env()
        with patch.object(eval44, 'FootSensors', return_value=env):
            scores = eval44.evaluate(env, Passthrough(), bank, meta)
        a, b = scores['a'], scores['b']
        self.assertEqual((a['reps'], b['reps']), (2, 2))
        self.assertEqual((a['steps'], b['steps']), (33., 75.))
        self.assertEqual((a['completed'], b['completed']), (.5, 1.))
        self.assertEqual((a['pass_rate'], b['pass_rate']), (.5, .5))
        self.assertEqual(a['xy'], 0.)


if __name__ == '__main__':
    unittest.main()
