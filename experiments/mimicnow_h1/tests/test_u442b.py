"""U4.4.2b selection and dispatch regression tests. No hardware or training artifacts required."""
import unittest
from argparse import Namespace
from unittest.mock import patch
import learn442b
import profile442b
import defaults442b

def trial(lr=.00005,score=2.1,early=.8,lost=None,drop=0):
    return dict(lr=lr,score=score,early=early,lost=lost or [],forgot=drop)

def sample(n,free,seconds,tag=''):
    return dict(n=n,free_pct=free,timed_s=seconds,timed_steps=n*24*7,job=str(n)+tag)

class TestLargePolicy(unittest.TestCase):
    def test_preserve_existing_motions_first(self):
        best=trial()
        self.assertIs(learn442b.rank([trial(score=3,lost=['A01']),trial(score=4,drop=.02),best]),best)
        with self.assertRaises(ValueError):learn442b.rank([trial(lost=['A01'])])

    def test_quality_and_learning_speed(self):
        faster=trial(early=.95)
        self.assertIs(learn442b.rank([faster,trial(score=2.101)]),faster)
        higher=trial(score=2.11)
        self.assertIs(learn442b.rank([faster,higher]),higher)

    def test_throughput_within_reserve(self):
        rows=[sample(21504,9.99,1),sample(22016,10,2),sample(22272,14,3),sample(20480,16,1)]
        self.assertEqual(profile442b.choose(rows)['n'],22016)
        with self.assertRaises(ValueError):profile442b.choose([rows[0],rows[-1]])

    def test_repeat_excludes_unsafe_trial(self):
        rows=[sample(21504,12,1),sample(21504,8,1,'second'),sample(22016,11,5)]
        self.assertEqual(profile442b.choose(rows)['n'],22016)

    def test_repeat_uses_total_steps_over_total_time(self):
        rows=[sample(22016,13,10),sample(22016,12,12,'second')]
        r=profile442b.choose(rows)
        self.assertEqual(r['sps'],round(22016*24*14/22))
        self.assertEqual(r['free_pct'],12)

    def test_launch_parameters(self):
        p=dict(arm='CL',n=20480,rows=[dict(frames=892171)],widths=[1024,768,512],lr=.00005,
               distill=.22,horizon=24,minibatches=6)
        args=Namespace(n=None,job='simulated_only',pilot='example',rounds=36,check=12,seed=4401,resume=False)
        with patch.object(defaults442b,'verified_profile',return_value=p),patch.object(defaults442b,'verify_splits'), \
                patch.object(defaults442b,'source',return_value=([range(170)]*87,{})):
            cmd=defaults442b.resolve_large(args)
            self.assertEqual(cmd[cmd.index('--arms')+1],'CL')
            self.assertEqual(int(cmd[cmd.index('--n')+1]),20480)
            self.assertEqual(float(cmd[cmd.index('--lr')+1]),.00005)
            args.n=8192
            self.assertEqual(defaults442b.resolve_large(args)[2],'8192')
            args.n=1300
            with self.assertRaises(AssertionError):defaults442b.resolve_large(args)
