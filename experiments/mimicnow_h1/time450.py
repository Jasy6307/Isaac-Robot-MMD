"""Estimate elapsed compute for the actual inherited run segments, not R&D or queue time."""
from bank44 import read,save,ROOT
from datetime import datetime
D=ROOT/'U450'
def stamp(p):return p.stat().st_mtime
def at(t):return datetime.fromtimestamp(t).isoformat(timespec='seconds')
rows=[]
def add(tag,name,steps,count,start,end):
    a,b=stamp(ROOT/start),stamp(ROOT/end)
    assert 0<b-a<7200,(name,a,b)
    rows.append(dict(tag=tag,stage=name,rounds=steps,n=count,samples=count*24*steps,first=start,last=end,start=at(a),end=at(b),seconds=round(b-a,3)))
def policy(t,i):return f'{t}/policy{i:04}.pt'
def single(t,i,n):add('A',t,i,n,t+'/pid.txt',policy(t,i))
for name in ('U41c','U41d'):
    single(name,int(read(ROOT/name/'best.json')['path'][6:10]),4096)
for stage,key in [('U42','lineage'),('U43','lineage')]:
    for v in read(ROOT/stage/'freeze.json')[key]:single(v['args']['run'],v['step'],v['args']['n'])
add('A','U442b',36,22016,'U442b/full/kit0.pid',policy('U442b/full/CL',36))
for name,n in [('U444/adapt',180),('U444/focus',60)]:single(name,n,22016)
add('A','U444c',192,22016,'U444c/pid.txt',policy('U444c/240',72))
add('A','U445 first',24,22016,'U445/pid.txt',policy('U445/240',24))
add('A','U445 resume',120,22016,'U445/resume/pid.txt',policy('U445/resume',144))
add('C','C scratch',144,22016,'U450/pid.txt',policy('U450/C',144))
add('B','B shared Kit',240,22016,policy('U450/C',144),policy('U450/B',240))
if (D/'Cplus/result.json').exists():
    add('C','C continued',336,22016,'U450/Cplus/pid.txt',policy('U450/Cplus',480))
sums={tag:{k:round(sum(r[k] for r in rows if r['tag']==tag),3) for k in ['rounds','samples','seconds']} for tag in 'ABC'}
print(sums)
save(D/'time.json',dict(rows=rows,totals=sums))
