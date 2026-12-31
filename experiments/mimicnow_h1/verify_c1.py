"""Read-only CPU regression preflight with access to historical runs prohibited."""
import sys,os
from pathlib import Path
root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
def isolation(event,args):
    if event!='open' or not isinstance(args[0],(str,os.PathLike)):return
    p=Path(os.path.abspath(args[0]))
    if p.is_relative_to(root) and p!=root and p.relative_to(root).parts[0].lower()!='c1':
        raise PermissionError('Historical data dependency: '+str(p))
if __name__=='__main__':
    sys.addaudithook(isolation)
    import c1,c1_train
    c1.check()
    for mode in ('train','continue'):
        c1_train.launch(None,mode,None,True)
    from unittest.mock import patch
    with patch.object(c1,'SEAL','0'*64):
        try:c1.manifest()
        except AssertionError:pass
        else:raise RuntimeError('Invalid seal accepted')
    print('PASS isolated C1 preflight and invalid digest rejection')
