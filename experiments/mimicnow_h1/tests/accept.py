"""Run from experiments/mimicnow_h1. Every report gets a new directory."""
import json
import platform
import sys
import unittest
from datetime import datetime
from hashlib import sha256

import torch
from pxr import Usd
from src.spec import BASE
from .test_kinematics import METRICS

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.discover(str(BASE/"tests"),top_level_dir=str(BASE))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    ok = result.wasSuccessful() and result.testsRun >= 6 and not result.skipped
    report = dict(passed=bool(ok), tests=result.testsRun, metrics=METRICS,
                  scope="Static OpenUSD / PyTorch CPU only", python=platform.python_version(),
                  torch=torch.__version__,usd=Usd.GetVersion(),
                  files={p.relative_to(BASE).as_posix():sha256(p.read_bytes()).hexdigest()
                         for folder in ("configs","src","tests")
                         for p in sorted((BASE/folder).glob("*")) if p.is_file()})
    path = BASE.parents[1]/"output/mimicnow_h1"/datetime.now().strftime("stage_a_%Y%m%d_%H%M%S_%f")
    path.mkdir(parents=True,exist_ok=False)
    (path/"result.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    print(path)
    print(METRICS)
    sys.exit(0 if ok else 1)
