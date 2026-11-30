"""Import compatibility for recorded Anon push experiments."""

import sys

if __spec__ is None:
    raise SystemExit('The standalone basic push course has been retired.')

import source_layout
from source.pmx_prototype.training.push_pipeline import campaign

sys.modules[__name__] = campaign
