"""Read-only reconciliation of U4.4 trial, profile, motion and video evidence."""
from argparse import Namespace
from pathlib import Path
import torch
from bank44 import HERE,RUN,HASH,CP,digest,read
import trials44
from launch44 import resolve


def verify():
    if not __debug__:
        raise RuntimeError('Integrity assertions require python without -O')
    torch.set_num_threads(2)
    assert digest(CP)==HASH
    profile=read(RUN/'profile.json')
    params=resolve(Namespace(job='verification_only',pilot='U44pilot',n=None,rounds=36,check=12,
                             seed=4401,resume=False))
    assert params[params.index('--n')+1]==str(profile['n'])
    evidence=read(RUN/'trials6.json')
    assert set(evidence)=={'AS','BS','CS','DS','CM','CL'}
    plan=read(RUN/'review/plan.json')
    approved=read(RUN/'size_choice.json')['best']
    assert profile['arm']==plan['best']==approved['arm']
    assert plan['files'][plan['best']]['sha256']==approved['weights']
    for tag,expected in evidence.items():
        path=RUN/('forget2' if tag[1]=='S' else 'size')/tag
        assert trials44.audit(path)==expected and expected['checkpoint']==plan['files'][tag]['sha256']
    print('Matched trial checkpoints',len(evidence))
    for job,period in [('default_gate',4),('default_full',12)]:
        folder=RUN/job
        proof=trials44.audit(folder/profile['arm'],period*3,period)
        assert proof==read(folder/'audit.json')
        assert proof['seen']==profile['n']*24*period*3
        print(job,proof['seen'],'steps verified')
    review=RUN/'review'
    report=read(review/'audit.json')
    assert report['verified'] and report['trajectories']==12208 and report['checked_movies']==42
    assert report['plan']==digest(review/'plan.json') and report['script']==digest(HERE/'audit44.py')
    for tag,r in report['runs'].items():
        assert r['raw']==digest(review/tag/'raw.npz') and r['summary']==digest(review/tag/'summary.json')
        assert r['checkpoint']==digest(Path(plan['files'][tag]['file']))
        for key,movie in r['movies'].items():
            assert movie['sha256']==digest(review/tag/(key+'.npz'))
    videos=RUN/'render'
    movie=read(videos/'videos.json')
    page=read(videos/'review.json')
    assert movie['plan']==page['plan']==report['plan']
    assert page['videos']==digest(videos/'videos.json')
    assert page['page']==digest(HERE.parents[1]/'media/recordings/Anon_H1_U44.html')
    assert set(movie['videos'])=={'size','forget'}
    for key,film in movie['videos'].items():
        assert film['sha256']==digest(HERE.parents[1]/'media/recordings'/f'Anon_H1_U44_{key}.mp4')
        assert film['fps']==30 and film['frames']==1069 and film['raw_frames']==1069
    dance=read(RUN/'dance/results.json')
    assert dance['candidate']['checkpoint']==approved['weights']
    assert dance['candidate']['actual']==digest(RUN/'dance/actual.npz')
    assert dance['baseline']['active_steps']==391 and dance['candidate']['active_steps']==381
    third=read(RUN/'dance_render/audit.json')
    assert digest(HERE.parents[1]/'media/recordings/Anon_H1_U44_dance.mp4')==third['sha256']
    assert third['frames']==720 and third['resolution']==[1280,720] and third['fps']==30
    assert third['captures']==512 and not third['audio']
    print('Verified',report['trajectories'],'matched traces,',report['checked_movies'],
          'recording sources, both trial videos, dance regression, and unchanged U4.3')


if __name__=='__main__':
    verify()
