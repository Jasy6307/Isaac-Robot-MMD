"""H1 variable-length feature bank and GPU random lookup benchmark."""
from pathlib import Path
import hashlib,json,os,time
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/'output/mimicnow_h1'
RUN=ROOT/'U44'
CP=ROOT/'U43/U4.3.pt'
HASH='2670a9fd18a90883b92a74df6f0e24eaf12b6967cde26895278b2acde56fbb12'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,obj):
    temp=p.with_suffix('.partial')
    temp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    os.replace(temp,p)
def event(kind,run,msg,**fields):
    obj=dict(ts=time.time(),kind=kind,run=run,msg=msg,**fields)
    with (RUN/'events.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(obj,ensure_ascii=False,allow_nan=False)+'\n')
    if (HERE/'dash44.html').is_file():
        from dash44 import publish
        publish(RUN)
    else:
        (RUN/'dashboard.html').write_text('<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=6><h1>爱音 H1 · U4.4</h1><p>'+msg+'</p>',encoding='utf8')
    print(time.strftime('%H:%M:%S'),run,kind,msg,flush=True)

def records(pilot=None,held=False):
    assert digest(CP)==HASH
    freeze=read(CP.parent/'freeze.json')
    for file,sha in freeze['inference_files'].items():assert digest(HERE.parents[1]/file)==sha
    for name,g,fld in [('U43dev','old','manifest'),('U43extra','old','extra'),('U43blind','blind','blind_sha256')]:
        if g=='blind' and not held:continue
        folder=ROOT/name
        assert digest(folder/'manifest.json')==freeze[fld]
        for k,m in read(folder/'manifest.json').items():yield folder,k,m,g
    if pilot:
        folder=ROOT/pilot
        split=read(folder/'split.json')
        data=read(folder/'manifest.json')
        assert len(set(split['train']+split['test']))==len(data)==len(split['train'])+len(split['test'])
        for part,group in [('train','new'),('test','test')]:
            if part=='test' and not held:continue
            for k in split[part]:yield folder,k,data[k],group

def source(pilot=None,held=False):
    refs=[];meta={};sources=set()
    for folder,k,m,g in records(pilot,held):
        path=folder/(k+'.npz')
        assert k not in meta and path.is_file() and digest(path)==m['ref_hash']
        assert g=='blind' or not m['qa']['warnings']
        original=m['original']['sha256']
        assert original not in sources
        sources.add(original)
        with np.load(path) as f:x=f['x'].astype('f')
        assert x.shape==(m['steps']+61,80) and np.isfinite(x).all()
        refs.append(x)
        meta[k]=dict(name=m['name'],group=g,hash=m['ref_hash'],source=original,steps=m['steps'])
    return refs,meta

def features(x):
    from src.u43 import prepare
    f,s,b=prepare(x)
    return np.column_stack([f,s.reshape(len(x),24),b]).astype('f')

class Bank:
    def __init__(self,packed,lengths,device):
        import torch
        assert packed.shape==(sum(lengths),373) and min(lengths)>61
        self.lengths=torch.tensor(np.asarray(lengths)-1,dtype=torch.long,device=device)
        self.offset=torch.tensor(np.r_[0,np.cumsum(lengths)[:-1]],dtype=torch.long,device=device)
        self.data=torch.as_tensor(packed,device=device)
    def __call__(self,k,t):return self.data[self.offset[k]+t]
    @classmethod
    def load(cls,path,device):
        x=read(path/'meta.json')
        file=path/'packed.npy'
        if digest(file)!=x['sha256']:raise ValueError('Corrupt cache')
        return cls(np.load(file,mmap_mode='c'),x['lengths'],device)

def create(path,refs):
    path.mkdir(exist_ok=False)
    lengths=list(map(len,refs))
    out=path/'packed.npy'
    mm=np.lib.format.open_memmap(out,mode='w+',shape=(sum(lengths),373),dtype='f')
    a=0
    for x in refs:
        mm[a:a+len(x)]=x
        a+=len(x)
    mm.flush()
    del mm
    save(path/'meta.json',dict(lengths=lengths,sha256=digest(out)))

def bench():
    import torch,tempfile
    RUN.mkdir(exist_ok=True)
    if (RUN/"cache.json").exists():raise FileExistsError("Existing cache benchmark")
    event('note','cache','加载 U4.3 开发及扩充动作，准备 100 至 5000 条变长缓存压力测试')
    torch.set_num_threads(2)
    torch.manual_seed(4400)
    refs,meta=source()
    assert len(refs)==75
    examples=list(map(features,refs))
    stats=[]
    for n in [100,500,1000,5000]:
        samples=[examples[j%len(examples)] for j in range(n)]
        with tempfile.TemporaryDirectory(dir=RUN) as tmp:
            path=Path(tmp)/'cache'
            start=time.perf_counter()
            create(path,samples)
            build=time.perf_counter()-start
            torch.cuda.synchronize()
            start=time.perf_counter()
            bank=Bank.load(path,'cuda')
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            keys=torch.randint(n,(66,24576),device='cuda')
            t=(torch.rand(keys.shape,device='cuda')*bank.lengths[keys]).long()
            for k,r in zip(keys[:2],t[:2]):bank(k,r)
            begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            begin.record()
            for k,r in zip(keys[2:],t[2:]):obj=bank(k,r)
            end.record()
            torch.cuda.synchronize()
            ms=begin.elapsed_time(end)/64
            ids=torch.arange(n,device='cuda')
            for r in [torch.zeros_like(ids),bank.lengths,bank.lengths//2]:
                assert np.array_equal(bank(ids,r).cpu().numpy(),np.stack([s[i] for s,i in zip(samples,r.cpu().tolist())]))
            assert np.array_equal(obj.cpu().numpy(),np.stack([samples[j][i] for j,i in zip(keys[-1].tolist(),t[-1].tolist())]))
            info=dict(count=n,slots=n,unique=75,frames=len(bank.data),mib=bank.data.numel()*4/2**20,
                      load_s=elapsed,build_s=build,gather_ms=ms,ok=True,batch=24576,sha256=read(path/'meta.json')['sha256'])
            stats.append(info)
            del bank
            torch.cuda.empty_cache()
            save(RUN/'cache.json',stats)
            event('cache','cache',f'{n} 个实际缓存槽，75 条源动作循环装填，GPU 查询 {ms:.3f} ms',**info)

if __name__=='__main__':bench()
