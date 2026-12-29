"""Run the frozen U445 actor on either historical grid, then audit on CPU."""
import os, sys, traceback
from pathlib import Path
from unittest.mock import patch
import eval444c, eval444d
from bank44 import ROOT,HERE,read,save,digest

base_protocol=eval444c.protocol
U=ROOT/'U445'

def protocol(tag):
    with patch.object(eval444c,'U',ROOT/'U444c'):
        p=base_protocol('final')
    if tag=='before':
        return p
    assert tag=='final'
    lock=read(U/'locked.json')
    assert digest(HERE/'train445.py')==lock['script']
    assert digest(Path(lock['file']))==lock['sha256']
    assert read(U/'resume/result.json')['base_sha256']==p['model']
    p.update(model=lock['sha256'],checkpoint=lock['file'],training=lock,lock=digest(U/'locked.json'))
    for name in ('eval445.py','eval444d.py'):
        p['dependencies'][name]=digest(HERE/name)
    return p

if __name__=='__main__':
    group=sys.argv[1]
    mod={'train':eval444c,'held':eval444d}[group]
    dest=U/group
    dest.mkdir(exist_ok=True)
    with patch.multiple(mod,U=dest,protocol=protocol):
        (mod.audit if '--audit' in sys.argv else mod.run)('final')
