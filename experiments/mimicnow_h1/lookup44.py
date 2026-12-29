"""Repeated lookup timing; rows are taken from the verified training cache, no Kit."""
from bank44 import *
import torch
def lookup():
    torch.manual_seed(4400)
    torch.set_num_threads(2)
    cache=RUN/'forget2/cache'
    assert digest(cache/'packed.npy')==read(cache/'meta.json')['sha256']
    specs=read(cache/'meta.json')['lengths'][:75]
    original=np.load(cache/'packed.npy',mmap_mode='r')
    samples=[original[start:start+l] for start,l in zip(np.r_[0,np.cumsum(specs)[:-1]],specs)]
    measured=[]
    for row in read(RUN/'cache.json'):
        size=row['slots']
        refs=[samples[j%len(samples)] for j in range(size)]
        bank=Bank(np.concatenate(refs),list(map(len,refs)),'cuda')
        assert len(bank.data)==row['frames']
        times=[]
        for j in range(11):
            k=torch.randint(size,(32,24576),device='cuda')
            t=(bank.lengths[k]*torch.rand_like(k,dtype=torch.float32)).long()
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            for ids,frame in zip(k,t):v=bank(ids,frame)
            b.record()
            torch.cuda.synchronize()
            if j>=2:times.append(a.elapsed_time(b)/32)
        assert np.array_equal(v.cpu().numpy(),np.stack([refs[j][u] for j,u in zip(ids.tolist(),frame.tolist())]))
        measured.append(dict(slots=size,batch=24576,times_ms=times,median_ms=float(np.median(times)),max_ms=max(times)))
        print(size,measured[-1]['median_ms'],max(times))
        del bank
        torch.cuda.empty_cache()
    save(RUN/'lookup.json',measured)
if __name__=='__main__':lookup()
