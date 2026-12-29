"""Split regression checks for the U4.4 public launcher, without Isaac or a GPU."""
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

from bank44 import digest,save
import launch44

class HeldOutTests(unittest.TestCase):
    def setUp(self):
        td=TemporaryDirectory()
        self.addCleanup(td.cleanup)
        root=Path(td.name)
        cp=root/'U43/U4.3.pt'
        cp.parent.mkdir()
        run=root/'U44'
        (run/'forget2').mkdir(parents=True)
        self.enterContext(patch.multiple(launch44,ROOT=root,RUN=run,CP=cp))
        held=root/'U43blind/manifest.json'
        held.parent.mkdir()
        make=lambda k:{'original':{'sha256':k}}
        save(held,{str(k):make(str(k)) for k in range(16)})
        save(cp.parent/'freeze.json',dict(blind_sha256=digest(held)))
        for source in ['U44pilot','newbatch']:
            folder=root/source
            folder.mkdir()
            save(folder/'manifest.json',{'A':make(source)})
            save(folder/'split.json',dict(test=['A']))
            save(folder/'plan.json',{})
            save(folder/'seal.json',{p.name:digest(p) for p in folder.iterdir()})
        save(run/'forget2/protocol.json',dict(seal=digest(root/'U44pilot/seal.json')))

    def test_preserve_all_held_recordings(self):
        launch44.verify_splits('newbatch',{'R':dict(source='fresh')})
        for key in ['13','U44pilot','newbatch']:
            with self.subTest(key=key),self.assertRaises(ValueError):
                launch44.verify_splits('newbatch',{'R':dict(source=key)})

    def test_check_earlier_seal(self):
        save(launch44.ROOT/'U44pilot/split.json',dict(test=[]))
        with self.assertRaises(AssertionError):
            launch44.verify_splits('newbatch',{})
