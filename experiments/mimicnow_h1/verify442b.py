"""Read-only reconciliation of the hardware choice, trained checkpoints, and paired physical review."""
from pathlib import Path
import torch
from bank44 import HERE,HASH,CP,read,digest
from learn442b import RUN,assess,rank,RATES
from defaults442b import verified_profile

def verify():
    if not __debug__:raise ValueError('Do not suppress assertions')
    torch.set_num_threads(2)
    profile=verified_profile()
    choice=read(RUN/'lr_choice.json')
    proof=read(RUN/'lr_audit.json')
    rows=[]
    for job,rate in RATES.items():
        row,audit=assess(job,8192,rate)
        assert audit==proof[job]
        rows.append(row)
    assert rows==choice['items'] and rank(rows)==choice['best']
    full,proof=assess('full',profile['n'],profile['lr'])
    full_check=read(RUN/'full_audit.json')
    assert profile['lr']==choice['best']['lr']
    assert full_check==dict(selection=digest(RUN/'lr_choice.json'),profile=digest(RUN/'profile.json'),
                            full=full,proof=proof,pilot=choice['best'])
    lock=read(RUN/'locked.json')
    locked=digest(RUN/'locked.json')
    assert lock=={k:{f:full_check[k][f] for f in ('file','sha256')} for k in ('pilot','full')}
    rev=RUN/'review'
    report=read(rev/'audit.json')
    plan=read(rev/'plan.json')
    assert report['verified'] and report['lock_sha256']==locked and report['plan']==digest(rev/'plan.json')
    assert report['script']==digest(HERE/'audit442b.py') and report['eval_script']==digest(HERE/'eval44.py')
    assert report['checked_movies']==35 and report['trajectories']==8720
    assert set(report['runs'])=={'U43','CS','CL','pilot','full'}
    for tag,record in report['runs'].items():
        assert record['checkpoint']==digest(Path(plan['files'][tag]['file']))==plan['files'][tag]['sha256']
        assert record['raw']==digest(rev/tag/'raw.npz') and record['summary']==digest(rev/tag/'summary.json')
        assert len(record['items'])==109
        for key,m in record['movies'].items():
            assert digest(rev/tag/(key+'.npz'))==m['sha256']
        print(tag,{g:(r['majority']['passed_count'],round(r['macro']['rate']*100,3)) for g,r in record['groups'].items()})
    dance=RUN/'dance'
    matched=read(dance/'comparison.json')
    assert matched['lock_sha256']==locked
    for tag in ('pilot','full'):
        target=dance/tag
        assert digest(target/'results.json')==matched['results_sha256'][tag]
        result=read(target/'results.json')
        d=result['candidate']
        assert d['checkpoint']==lock[tag]['sha256']==report['runs'][tag]['checkpoint']
        assert digest(target/'actual.npz')==d['actual']
        assert set(d['items'])=={'D01','D02','D03','D04'}
        assert d['active_steps']==sum(min(120,x['steps']) for x in d['items'].values())
        print(tag,'dance',d['passed'],d['active_steps'])
    video=read(RUN/'render/audit.json')
    assert video['review']==digest(rev/'audit.json') and video['plan']==report['plan']
    assert video['lock']==locked and video['columns']==['CL','pilot','full']
    assert video['script']==digest(HERE/'movie442b.py') and video['fps']==30 and not video['audio']
    assert video['sha256']==digest(HERE.parents[1]/'media/recordings/Anon_H1_U442b.mp4')
    assert video['resolution']==[1280,720] and video['replica']==0
    assert [t['key'] for t in video['timeline']]==['A01','R09','A17','R01']
    assert video['frames']==sum(t['frames'] for t in video['timeline'])
    for key,src in video['sources'].items():
        assert src['checkpoint']==report['runs'][key]['checkpoint']
    print('Video verified',video['frames'],'frames')
    assert digest(CP)==HASH
    print('Reconciled 4 rate trials,',len(profile['rows']),'stress tests, full run, paired 8720 rollouts and eight dance runs. U4.3 unchanged.')

if __name__=='__main__':verify()
