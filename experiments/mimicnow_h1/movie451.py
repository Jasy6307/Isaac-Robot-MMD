"""Three generations of measured Isaac trajectories, same reference and replica."""
import sys,os,traceback,argparse
import numpy as np
from movie444 import archives,film,measures,title,overlay
from bank44 import ROOT,read,digest
from unittest.mock import patch
from pathlib import Path
from render44 import WIDTH,HEIGHT
U=ROOT/'U451'
STYLE='fresh' if '--fresh' in sys.argv else 'train' if '--train' in sys.argv else 'held'
if '--delta' in sys.argv:STYLE='delta'
def title(clip, rows):
    from PIL import Image, ImageDraw
    from video44 import fit, verdict
    base = Image.new("RGB", (WIDTH, HEIGHT), "#101b2b")
    d = ImageDraw.Draw(base)
    fit(d, (20, 24), 500, clip["key"]+"    "+clip["title"], 23)
    fit(d, (1260, 24), 505, "U4.5.1    ·    首次实测结果  /  16 次通过数    ·    120 / 30 Hz",
        17, "#c7d6eb", "rm", False)
    for j, r in enumerate(rows):
        a, b, tint = j*320, (j+1)*320, film.COLORS[j]
        d.rectangle((a, 47, b-1, 85), fill="#1b2b43")
        d.rectangle((a, 83, b-1, 85), fill=tint)
        if r["kind"] == "actual":
            fit(d, (a+12, 64), 149, r["label"], 18, tint)
            fit(d, (b-12, 64), 143, f"{verdict(r['row'])}  {r['passes']}/16", 16,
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
    delta=STYLE=='delta'
    tags=['A','B','C']+(['last'] if delta else [])
    libs=[archives(U/('eval_'+tag)) for tag in tags]
    assert len({z[2]['model'] for z in libs})==len(tags)
    assert all(z[1]==libs[0][1] for z in libs)
    labels=['A 冻结','B 续训','C '+str(read(U/'locked.json')['step'])]+(['C 1920'] if delta else [])
    manifest=read(ROOT/'U443/library/manifest.json')
    manifest.update(read(ROOT/'U450/fresh/manifest.json'))
    proof=dict(hashes=libs[-1][4],all_hashes=[z[4] for z in libs],models=[z[2]['model'] for z in libs],fps=30,resolution=[1280,720],audio=False,timeline=[])
    cuts=[];start=0
    names=([k for k in libs[0][1] if (libs[2][2]['items'][k]['pass_rate']>=.5)!=(libs[3][2]['items'][k]['pass_rate']>=.5)] if delta else read(U/'cuts.json')[STYLE])
    for name in names:
        rows=[]
        for group,label in zip(libs,labels):
            folder=group[0]
            ref,act,stats=film.load_take(folder,name,*group[1:4],fk)
            with np.load(folder/(name+'.npz')) as f:measures(act,f['x'][1:])
            act.update(label=label,passes=sum(group[2]['items'][name]['outcomes']))
            rows.append(act)
        assert all(np.array_equal(a['origin'],rows[0]['origin']) for a in rows)
        with np.load(libs[-1][1][name]['path']) as f:measures(ref,f['x'][1:])
        ref.update(label='新版参考')
        if not delta:rows.insert(0,ref)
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
def main():
    args=argparse.Namespace(folder=U/('render_'+STYLE),run=U/('eval_last' if STYLE=='delta' else 'eval_C'),source=False,video=film.MEDIA/f'Anon_H1_U451_{STYLE}.mp4')
    check='--check' in sys.argv
    if not check:
        args.folder.mkdir()
        (args.folder/'pid.txt').write_text(str(os.getpid()))
        sys.path[:0]=[str(film.ROOT),str(film.ROOT/'source/pmx_prototype')]
        from isaacsim import SimulationApp
        app=SimulationApp({'headless':True,'width':1280,'height':720,'renderer':'RaytracedLighting','anti_aliasing':1,'extra_args':['--/app/asyncRendering=false']})
    rc=1
    try:
        with patch.multiple(film,title=title,overlay=overlay,COLORS=('#eeeefc','#ffc189','#bcdcff','#73efd2')):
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
