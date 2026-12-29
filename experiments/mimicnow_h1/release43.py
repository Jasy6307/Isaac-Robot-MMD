"""Verify the frozen actor, split, sidecars, matched rollouts and 720p presentation."""
import base64,json,re,shutil,subprocess
from pathlib import Path
from src.motion_library import digest
from highlights43 import GROUPS
base=Path(__file__).resolve().parents[2]
root=base/'output/mimicnow_h1'
out=root/'U43eval'
media=base/'media/recordings'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def verify_page(page,main,prior):
    html=page.read_text(encoding='utf8')
    script,=re.findall(r'<script>(.*?)</script>',html,re.S)
    assert '/*CLIPS*/' not in script
    items=json.JSONDecoder().raw_decode(script.split('const all=',1)[1])[0]
    assert len(items)==len(main['metrics'])==91
    assert {c['id'] for c in items}==set(main['metrics'])
    ids=re.findall(r'\bid="([a-zA-Z0-9_-]+)"',html.split('<script>')[0])
    assert len(set(ids))==len(ids)
    for link in re.findall(r'href="(Anon_H1_U43_[a-z]+\.mp4)',html):
        assert (page.parent/link).is_file()
    assert set(re.findall(r'(?:\$|set|metrics)\("([\w-]+)"(?=[,)])',script))<=set(ids)
    assert all(f'{key}{side}' in ids for key in ('target','measured','load') for side in range(2))
    for clip in items:
        key=clip['id']
        for tag,report in (('trial',main),('baseline',prior)):
            m=report['metrics'][key]
            assert all(v==m[k] for k,v in clip[tag].items())
        t=clip['trial']
        assert (page.parent/t['video']).is_file()
        for k,unit in (('loaded',1),('height',4)):
            assert len(base64.b64decode(clip['feet'][k],validate=True))==2*unit*t['steps']
    if shutil.which('node'):
        subprocess.run(['node','--check'],input=script.encode('utf8'),check=True)
    print('verified page for',len(items),'clips and',len(ids),'controls')
def run():
    frozen=read(root/'U43/freeze.json')
    sha=digest(root/'U43/U4.3.pt')
    older=digest(root/'U42/U4.2.pt')
    main=read(out/'result.json')
    prior=read(out/'baseline.json')
    proof=read(out/'verified.json')
    compare=read(out/'comparison.json')
    direction=read(out/'direction.json')
    groups=read(out/'groups.json')
    assert groups['U43']==sha and groups['U42']==older
    assert groups['history']==digest(root/'U42eval/result.json')
    assert set(groups['failures'])=={k for k,v in main['metrics'].items() if not v['passed']}
    focus=read(out/'focus.json')
    assert sha==frozen['sha256']==proof['sha256']==main['sha256']==focus['checkpoint']==direction['current']==compare['sha256']
    assert older==prior['sha256']==direction['baseline']==frozen['seed_actor_sha256']
    assert proof['result_sha256']==digest(out/'result.json')
    page=media/'Anon_H1_U43.html'
    assert digest(page)==proof['viewer_sha256']
    verify_page(page,main,prior)
    for f,h in frozen['inference_files'].items():assert digest(base/f)==h
    assert frozen['script']==digest(Path(__file__).with_name('u43_eval.py'))
    assert digest(Path(focus['file']))==focus['sha256']
    assert [v['key'] for v in focus['clips']]==sum(GROUPS.values(),[])
    assert sum(v['length'] for v in focus['clips'])==focus['frames']
    summary={}
    seen=set()
    raw=set()
    for group,src,count in [('dev','U43dev',54),('new','U43blind',16),('extra','U43extra',21)]:
        verified=proof['videos'][group]
        assert verified['baseline_checkpoint_sha256']==older and verified['checkpoint_sha256']==sha
        assert verified['baseline_sha256']==digest(out/'baseline.json')
        video=media/verified['name']
        assert digest(video)==verified['sha256']
        assert digest(out/(video.stem+'_timeline.json'))==verified['timeline_sha256']
        bank=read(root/src/'manifest.json')
        assert len(bank)==count and set(bank)==set(verified['traces'])==set(compare[group]['items'])==set(direction[group]['items'])
        assert not set(bank)&seen
        seen.update(bank)
        split=[k for k in main['metrics'] if k in bank]
        start=0
        maxerr=0.
        for k in split:
            r=bank[k]
            old=prior['metrics'][k]
            m=main['metrics'][k]
            assert digest(root/src/(k+'.npz'))==r['ref_hash']==m['ref_hash']==old['ref_hash']
            assert r['original']['sha256'] not in raw
            raw.add(r['original']['sha256'])
            assert m['planned']==r['steps']+60 and m['video_start']==start and m['video']==video.name
            start+=m['planned']
            v=compare[group]['items'][k]
            assert v['frames']==min(m['steps'],old['steps'])
            maxerr=max(maxerr,v['replay_error_rad'])
            for tag,path in [('U4.3',out),('U4.2',out/'baseline')]:
                for ext,field in [('.npz','poses'),('.pt','trace')]:
                    assert digest(path/(k+ext))==verified['traces'][k][tag][field]
        assert maxerr<5.e-5 and start==verified['frames']
        def result(res):
            metrics=res['metrics']
            return dict(passed=[k for k in split if metrics[k]['passed']],
                  finished=[k for k in split if not metrics[k]['terminated']],
                  active=[k for k in split if metrics[k]['completed_active']],
                  failed={k:metrics[k]['fail'] for k in split if not metrics[k]['passed']})
        warnings={k:bank[k]['qa']['warnings'] for k in split if bank[k]['qa']['warnings']}
        assert group=='new' or not warnings
        summary[group]=dict(count=len(split),warnings=warnings,U42=result(prior),U43=result(main),frames=start,
                            video=str(video),digest=verified['sha256'],peak_replay_error=maxerr)
        print(group,len(result(prior)['passed']),'->',len(result(main)['passed']),'of',count, 'QA',len(warnings),
              'frames',start,'peak replay error',maxerr)
    assert len(raw)==len(seen)==91 and seen==main['metrics'].keys()==prior['metrics'].keys()
    training=[]
    for p in frozen['lineage']:
        f=Path(p['source'])
        assert digest(f)==p['sha256'] and digest(f.parent/'entry.py')==p['entry_sha256']
        assert all(k[0] in 'CSDNEPAB' for k in read(f.parent/'training.json')['keys'])
        training.append(dict(name=p['args']['run'],step=p['step'],n=p['args']['n'],samples=p['step']*p['args']['n']*24))
    record=dict(sha256=sha,source=frozen['source'],training=training,steps=sum(r['step'] for r in training),
               samples=sum(r['samples'] for r in training),rollouts=2*len(seen),groups=summary,highlights=focus,
               evidence={s:digest(out/s) for s in ('result.json','baseline.json','verified.json','comparison.json',
                                                    'direction.json','groups.json','focus.json')},viewer=str(page))
    (out/'delivery.json').write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print('PASS',sha,'steps',record['steps'],'samples',record['samples'])
if __name__=='__main__':run()
