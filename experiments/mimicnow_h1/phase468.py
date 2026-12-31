"""Reference-only event masks. Index 0 is reset, t=1..L is scored."""
from bank466 import U as BANK,read,digest,np
PREV=BANK.parent/'U467'
U=BANK.parent/'U468'
PARENT='a1c8e6d31cd7018be0e7fc4e4aa1cd04df4d03a60e4697719782c463010c579d'
CK=PREV/'to1440/policy1440.pt'
def baseline():
    assert digest(CK)==PARENT==read(PREV/'choice.json')['selected']['model']
    return read(PREV/'to1440/check1440.json')
def phases(z):
    air=np.min(z,axis=1)>.03
    # Discard an isolated high frame before computing takeoffs.
    air=air & (np.r_[False,air[:-1]]|np.r_[air[1:],False])
    start=np.flatnonzero(air & np.r_[True,~air[:-1]])
    land=np.flatnonzero(~air & np.r_[False,air[:-1]])
    pre=np.zeros(len(z),bool);post=pre.copy()
    for i in start:pre[max(0,i-8):i]=True
    for i in land:post[i:i+12]=True
    return np.column_stack([pre,air,post&~air])
def build(meta,data,lengths):
    tables=[];targets=[];counts=[]
    for v,a in zip(meta.values(),np.split(data,np.cumsum(lengths)[:-1]),strict=True):
        n=v['native_steps']
        h=a[:n,350:372:3].reshape(n,2,4).min(2)
        mask=phases(h)
        table=np.zeros((len(a),3),np.float32);table[:n]=mask
        tables.append(table)
        focal=np.flatnonzero(mask[:,0]|mask[:,1])
        if not len(focal):focal=np.flatnonzero((h<.025).sum(1)==1)
        if not len(focal):focal=np.arange(n)
        targets.append(focal[np.linspace(0,len(focal)-1,64).astype(int)])
        counts.append(mask.sum(0).tolist())
    return np.concatenate(tables),np.array(targets),counts
def report(items,prior,meta):
    from compare466 import score
    return {c:score(items,prior,[k for k,v in meta.items() if c in v['name']]) for c in ['跳跃与落地','单脚支撑','落脚制动','高速移动']}|{'all':score(items,prior,list(meta))}
if __name__=='__main__':
    from bank466 import inputs
    m,d,l,_=inputs();p=baseline()
    t,f,c=build(m,d,l)
    print(t.sum(0),sum(v[1]>0 for v in c),f.shape)
    print([(k,r['n'],r['passed']) for k,r in report(p,p,m).items()])
