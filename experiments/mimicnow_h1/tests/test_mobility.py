import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import torch
from src.motion_library import MotionLibrary, build, validate
from src.mobility import generate


class MobilityTests(unittest.TestCase):
    def test_goal_poses(self):
        for k in range(1,9):
            x,ankles,angles,events=generate(k)
            contacts,quality=validate(x,(ankles,angles))
            self.assertGreater(quality['foot_gap_m'],0)
            self.assertTrue(contacts[-60:].all())
            self.assertEqual(len(events),{2:4,7:4,8:2}.get(k,1))
            for e in events:
                mid=(e['start']+e['end'])//2
                self.assertFalse(contacts[mid,e['foot']])
                self.assertTrue(contacts[mid,1-e['foot']])
            if k==1:
                self.assertGreaterEqual((~contacts[:,1]).sum(),60)
            if k==8:
                self.assertAlmostEqual(np.arctan2(x[-1,6],x[-1,3]),np.pi/4,places=5)

    def test_storage(self):
        from contextlib import redirect_stdout
        import io
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)/'test'
            with redirect_stdout(io.StringIO()):
                build(dest)
            lib=MotionLibrary(dest)
            self.assertEqual(len(lib.clips),22)
            for name,clip in lib.clips.items():
                n=clip['frames']
                x,c=lib.window(name,n-61,60)
                self.assertEqual(x.shape,(61,80))
                self.assertEqual(c.shape,(61,2))
                with self.assertRaises(IndexError):
                    lib.window(name,n-60,60)
            del lib,x,c
            with (dest/'contacts.npy').open('ab') as f:
                f.write(b'0')
            with self.assertRaises(ValueError):
                MotionLibrary(dest)
