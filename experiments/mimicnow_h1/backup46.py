"""Second windows, preserving original time. Concentrate extra QA on scarce movement types."""
from pool46 import *
def main():
    history=prior()
    families={v['row']['动作库']+'_'+v['row']['编号'].rsplit('_',1)[0] for v in history.values()}
    neighbors=read(W/'neighbors.json')
    out={}
    for k,d in read(W/'extra.json').items():
        if history.keys()&set(neighbors[k]):continue
        r=d['row']
        with np.load(LIB/r['归一化相对路径']) as f:
            sl=slice(d['start'],d['start']+d['steps']+1)
            y=f['p'][sl];h=f['heights'][sl]
        speed=np.linalg.norm(np.diff(y[:,0,:2],axis=0),axis=1)*30
        fast=np.quantile(speed,.95)>1.65 and speed.mean()>.8
        air=(h.min(1)>.055).sum()>=4
        low=np.ptp(y[:,0,2])>.24
        if fast or air or low or d['family'] not in families:out[k]=d
    save(W/'backup.json',out)
    print('Backup',len(out),flush=True)
    work(out,int(sys.argv[1]))
if __name__=='__main__':main()
