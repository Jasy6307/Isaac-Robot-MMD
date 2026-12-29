import unittest

import torch

from source.train_workflow.utils.long_start_sampling import LongStartSampler, repeated_frames


def record(stage="long", passed=False):
    return dict(stage=stage, kind="coverage",
                results=[dict(start_s=3., completed=passed)] * 2)


class LongSamplingTests(unittest.TestCase):
    def test_filter_and_age(self):
        history = [record(), record("short"), record("full")]
        self.assertEqual(repeated_frames(history, 30, 300), [])
        history.append(record())
        self.assertEqual(repeated_frames(history, 30, 300), [90])
        self.assertEqual(repeated_frames(history, 30, 89), [])
        self.assertEqual(repeated_frames(history + [record(passed=True)] * 3, 30, 300), [])

    def test_mix_and_refresh(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            sampler = LongStartSampler()
            base = torch.full((100000,), 1.4)
            history = [record()]
            result = sampler.sample(base, history, 30, 10)
            self.assertAlmostEqual((result == 1.4).float().mean().item(), .70, delta=.01)
            self.assertEqual(len(result.unique()), 301)
            history.append(record())
            steps = (sampler.sample(base, history, 30, 10) * 30).round()
            distance = (steps - 90).abs()
            for mask, expected in ((steps == 42, .70), (distance == 0, .10),
                                   ((distance > 0) & (distance <= 3), .05)):
                self.assertAlmostEqual(mask.float().mean().item(), expected, delta=.01)
            self.assertEqual(len(steps.unique()), 301)
            self.assertFalse(sampler.sample(base * 0, history, 30, 0).any())
