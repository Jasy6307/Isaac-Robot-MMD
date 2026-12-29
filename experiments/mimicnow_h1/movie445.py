"""Three generations of measured Isaac trajectories, same reference and replica."""
import sys,os,traceback,argparse
import numpy as np
from movie444 import archives,film,measures,title,overlay
from bank44 import ROOT,read,digest
from unittest.mock import patch
from pathlib import Path
from render44 import WIDTH,HEIGHT
U=ROOT/'U445'
DANCE='--dance' in sys.argv
STYLE='dance' if DANCE else 'train' if '--train' in sys.argv else 'held'
def title(clip, rows):
    from PIL import Image, ImageDraw
    from video44 import fit, verdict
    base = Image.new("RGB", (WIDTH, HEIGHT), "#101b2b")
    d = ImageDraw.Draw(base)
    fit(d, (20, 24), 500, clip["key"]+"    "+clip["title"], 23)
    fit(d, (1260, 24), 505, "U4.4.5 · 舞蹈回归  /  单次实测" if DANCE else "U4.4.5    ·    首次实测结果  /  16 次通过数    ·    120 / 30 Hz",
        17, "#c7d6eb", "rm", False)
    for j, r in enumerate(rows):
        a, b, tint = j*320, (j+1)*320, film.COLORS[j]
        d.rectangle((a, 47, b-1, 85), fill="#1b2b43")
        d.rectangle((a, 83, b-1, 85), fill=tint)
        if r["kind"] == "actual":
            fit(d, (a+12, 64), 149, r["label"], 18, tint)
            fit(d, (b-12, 64), 143, verdict(r['row']) if DANCE else f"{verdict(r['row'])}  {r['passes']}/16", 16,
                "#8bf1cc" if r["row"]["passed"] else "#ffad9b", "rm")
        else:
            fit(d, (a+12, 64), 296, r["label"]+"   ·   "+r["key"], 18, tint)
        d.rectangle((a+14, 626, b-14, 631), fill="#344763")
        boundary = round(b-14-292*film.HOLD/r["planned"])
        d.line((boundary, 623, boundary, 634), fill="#fdf7de", width=2)
    return base
def prepare():
    from src.kinematics import Kinematics
    from src.robot import load
    fk=Kinematics(load())
    previous=ROOT/('U444c' if STYLE=='train' else 'U444d')
    libs=[archives(p) for p in (previous/'before',previous/'final',U/('held' if DANCE else STYLE)/'final')]
    assert libs[-1][2]['model']==read(U/'locked.json')['sha256']
    manifest=read(ROOT/'U443/library/manifest.json')
    proof=dict(hashes=libs[-1][4],models=[z[2]['model'] for z in libs],fps=30,resolution=[1280,720],audio=False,timeline=[])
    cuts=[];start=0
    if DANCE:return dances(fk,proof)
    for name in read(U/'cuts.json')[STYLE]:
        rows=[]
        for group,label in zip(libs,['U4.4.4b','U4.4.4c','U4.4.5']):
            folder=group[0]
            ref,act,stats=film.load_take(folder,name,*group[1:4],fk)
            with np.load(folder/(name+'.npz')) as f:measures(act,f['x'][1:])
            act.update(label=label,passes=sum(group[2]['items'][name]['outcomes']))
            rows.append(act)
        assert all(np.array_equal(a['origin'],rows[0]['origin']) for a in rows)
        with np.load(libs[-1][1][name]['path']) as f:measures(ref,f['x'][1:])
        ref.update(label='新版参考')
        rows.insert(2,ref)
        k=name.split('_')[1]
        for r in rows:r['native_steps']=manifest[k]['native_steps']
        cam,pan=film.frame_camera([ref,*rows],4)
        clip=dict(key=k,title=manifest[k]['name'],frames=ref['planned'],camera=cam,start=start,
            columns=[dict(steps=len(a['poses']),label=a['label'],passed=a.get('passes')) for a in rows])
        cuts.append((clip,rows,pan[:ref['planned']]))
        proof['timeline'].append(clip)
        start+=clip['frames']
    proof['frames']=start
    return proof,cuts,fk.names
def dances(fk,proof):
    import torch
    from eval443 import measured
    from dance432_audit import score
    paths=[ROOT/'U444d/dance/before',U/'dance/before',U/'dance/final']
    cuts=[]
    for i,k in enumerate(['D01','D02','D03','D04']):
        path=ROOT/'U43danceFix/inputs'/(k+'.npz')
        x=np.load(path)['x']
        ref=dict(kind='ref',key=k,label='修复舞蹈参考',poses=film.links(fk,x[1:]),height=x[1:,2],planned=180)
        measures(ref,x[1:])
        rows=[]
        for j,folder in enumerate(paths):
            c=read(folder/'results.json')['candidate']
            item=c['items'][k]
            assert c['checkpoint']==proof['models'][j] and item['ref_hash']==digest(path)
            f=folder/(k+'.pt')
            assert digest(f)==item['sha256']
            tr=torch.load(f,map_location='cpu',weights_only=True)
            row=score(x,tr)
            s=tr['s1'][:,0].numpy()
            y=measured(s)
            n=len(y)
            r=dict(kind='actual',key=k,label=['U4.4.4b','U4.4.4c','U4.4.5'][j],row=row,planned=180,
                poses=film.links(fk,y),height=s[:,2],xy=np.linalg.norm(s[:,:2]-x[1:n+1,:2],axis=1),
                q=np.abs(np.rad2deg(s[:,13:44]-x[1:n+1,18:49])).mean(1))
            measures(r,y)
            rows.append(r)
        rows.insert(2,ref)
        cam,pan=film.frame_camera([ref,*rows],4)
        clip=dict(key=k,title=item['name'],frames=180,camera=cam,start=i*180,
            columns=[dict(steps=len(a['poses']),label=a['label']) for a in rows])
        cuts.append((clip,rows,pan[:180]))
        proof['timeline'].append(clip)
    proof['frames']=720
    return proof,cuts,fk.names
def main():
    args=argparse.Namespace(folder=U/('render_'+STYLE),run=U/('held' if DANCE else STYLE)/'final',source=False,video=film.MEDIA/f'Anon_H1_U445_{STYLE}.mp4')
    check='--check' in sys.argv
    if not check:
        args.folder.mkdir()
        (args.folder/'pid.txt').write_text(str(os.getpid()))
        sys.path[:0]=[str(film.ROOT),str(film.ROOT/'source/pmx_prototype')]
        from isaacsim import SimulationApp
        app=SimulationApp({'headless':True,'width':1280,'height':720,'renderer':'RaytracedLighting','anti_aliasing':1,'extra_args':['--/app/asyncRendering=false']})
    rc=1
    try:
        with patch.multiple(film,title=title,overlay=overlay,COLORS=('#ffc189','#bcdcff','#eeeefc','#73efd2')):
            data=prepare()
            if check:film.check(data)
            else:
                from source.train_workflow.utils.media import viewport_avi_recorder as recorder
                capture=recorder._capture_viewport_rgb
                def ready():
                    rgb=capture()
                    if rgb is None or rgb.shape!=(720,1280,3):
                        vp=recorder._resolve_viewport()
                        print('Viewport retry',getattr(rgb,'shape',None))
                        if vp is not None:
                            vp.set_texture_resolution((1280,720))
                            vp.camera_path='/World/Camera'
                        for _ in range(15):app.update()
                        rgb=capture()
                    return rgb
                with patch.object(recorder,'_capture_viewport_rgb',ready):
                    film.record(app,data,args)
        rc=0
    except Exception:traceback.print_exc()
    finally:
        if not check:app.close(exit_code=rc)
    raise SystemExit(rc)
if __name__=='__main__':main()
