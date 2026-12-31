from repair470 import *
import traceback
def worker(arg):
    k,name=arg
    try:
        optimize(k,U/name)
        return k,'done'
    except Exception:return k,traceback.format_exc()
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    name=sys.argv[1];(U/name).mkdir()
    with ProcessPoolExecutor(5) as pool:
        for out in pool.map(worker,[(k,name) for k in (sys.argv[2:] or motions())]):print('RESULT',out,flush=True)
