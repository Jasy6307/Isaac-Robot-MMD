"""Reference vs reference and frozen actor matched comparison."""
from eval473 import ARMS, U,read,digest,protocol,sys,patch
from movie444 import archives
import movie443 as film
from movie443 import WIDTH,HOLD,COLORS
import numpy as np
overlay=film.overlay
def heights(base,clip,rows,images,step):
    from PIL import ImageDraw
    from video44 import fit
    out=overlay(base,clip,rows,images,step)
    d=ImageDraw.Draw(out)
    for j,r in enumerate(rows):
        i=step-1
        measured=f"{r['z'][i]:.1f}" if i<len(r['z']) else '—'
        mid=160+320*j
        d.rounded_rectangle((mid-135,573,mid+135,605),6,fill='#16263c')
        fit(d,(mid,589),257,f"足底 {measured}  /  参考 {r['target'][i]:.1f} cm",16,'#edf1ff','mm',False)
    return out
def title(clip, rows):
    from PIL import Image, ImageDraw
    from video44 import fit, verdict
    base = Image.new("RGB", (1280, 720), "#101b2b")
    d = ImageDraw.Draw(base)
    label=clip["key"]+"    "+clip["title"]
    fit(d, (20, 24), 466, label if len(label)<=44 else label[:43]+'…', 23)
    fit(d, (1260, 24), 405, "U4.7.4  ·    冻结 U4.6.8    /    第 1 位置", 17, "#c7d6eb", "rm", False)
    width = WIDTH // len(rows)
    for j, r in enumerate(rows):
        a, b = j*width, (j+1)*width
        d.rectangle((a, 47, b-1, 85), fill="#1b2b43")
        color = COLORS[j]
        d.rectangle((a, 83, b-1, 85), fill=color)
        if r["kind"] == "actual":
            row = r["row"]
            left = {"old":"历史", "fix":"修复", "raw":"初版", "new":"新版"}.get(r["key"].partition("_")[0], "")
            fit(d, (a+14, 64), width-115, r['label'], 18, color)
            fit(d, (b-14, 64), 84, verdict(row), 17, "#8bf1cc" if row["passed"] else "#ffad9b", "rm")
        elif r["kind"] == "ref":
            fit(d, (a+14, 64), width-28, r['label'], 18, color)
        else:
            fit(d, (a+14, 64), width-28, "重定向前    ·    18 个源点位", 18, color)
        d.rectangle((a+14, 626, b-14, 631), fill="#344763")
        if r["kind"] != "source":
            boundary = round(b-14-(width-28)*HOLD/r["planned"])
            d.line((boundary, 623, boundary, 634), fill="#fdf7de", width=2)
    return base




def prepare(args):
    import torch
    from src.motion_library import geometry
    torch.set_num_threads(2)
    def sole(x):
        return np.maximum(0,100*geometry(x[1:].astype(float))[2][...,2].min((1,2)))
    from src.kinematics import Kinematics
    from src.robot import load
    runs=[archives(U/'final'/m/'eval') for m in ARMS]
    for d,p,s,audit,h in runs:
        assert all(s[k]==v for k,v in protocol(d.parent).items())
        assert p==runs[0][1] and s['model']==runs[0][2]['model']
    proof=dict(hashes=runs[0][4],arms=dict(zip(ARMS,[r[4] for r in runs])),model=s['model'],fps=30,resolution=[1280,720],audio=False,timeline=[])
    fk=Kinematics(load())
    cuts=[]
    start=0
    for k in args.clips:
        rows=[]
        for (d,p,s,audit,h),label in zip(runs,['原版','起跳前馈','目标软限幅','前馈＋软限幅']):
            ref,v,stamp=film.load_take(d,k,p,s,audit,fk)
            with np.load(d/(k+'.npz')) as log,np.load(p[k]['path']) as lib:
                v['z']=sole(log['x'])
                v['target']=sole(lib['x'])
            if rows:assert first==[stamp['slot'],stamp['origin']]
            else:first=[stamp['slot'],stamp['origin']]
            v['label']=label+'   ·   '+str(sum(s['items'][k]['outcomes']))+'/16'
            rows.append(v)
        camera,pan=film.frame_camera([ref]+rows,4)
        entry=dict(key=k,title=p[k]['name'],camera=camera,start=start,frames=ref['planned'],
            columns=[dict(steps=len(r['poses']),kind=r['kind'],key=k) for r in rows])
        proof['timeline'].append(entry)
        cuts.append((entry,rows,pan))
        start+=entry['frames']
    proof['frames']=start
    return proof,cuts,fk.names

from types import SimpleNamespace
import os,traceback
def main():
    split=sys.argv[1]
    items=read(U/'lock.json')['plan']
    ids=[k for k,v in items.items() if v['group']==split]
    assert ids and split in ['CMU','100STYLE','prior']
    args=SimpleNamespace(run=U/'final/base/eval',source=False,folder=U/('render_'+split+('_full' if split=='CMU' else '')),
        video=film.MEDIA/'Anon_H1_U473'/(split+'.mp4'),clips=ids)
    with patch.object(film,'title',title),patch.object(film,'overlay',heights):
        if '--check' in sys.argv:return film.check(prepare(args))
        assert not args.video.exists()
        args.folder.mkdir()
        (args.folder/'pid.txt').write_text(str(os.getpid()))
        sys.path[:0]=[str(film.ROOT),str(film.ROOT/'source/pmx_prototype')]
        from isaacsim import SimulationApp
        app=SimulationApp(dict(headless=True,width=1280,height=720,renderer='RaytracedLighting',anti_aliasing=1,extra_args=['--/app/asyncRendering=false']))
        rc=1
        try:
            data=prepare(args)
            from source.train_workflow.utils.media import viewport_avi_recorder as recorder
            capture=recorder._capture_viewport_rgb
            def ready():
                rgb=capture()
                if rgb is None or rgb.shape!=(720,1280,3):
                    vp=recorder._resolve_viewport()
                    if vp is not None:
                        vp.set_texture_resolution((1280,720))
                        vp.camera_path='/World/Camera'
                    for _ in range(15):app.update()
                    rgb=capture()
                return rgb
            with patch.object(recorder,'_capture_viewport_rgb',ready):film.record(app,data,args)
            rc=0
        except Exception:traceback.print_exc()
        finally:app.close(exit_code=rc)
        raise SystemExit(rc)
if __name__=='__main__':main()

