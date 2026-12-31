"""Reference vs reference and frozen actor matched comparison."""
from eval470 import U,read,digest,protocol,sys,patch
from movie444 import archives
import movie443 as film
from movie443 import WIDTH,HOLD,COLORS
def title(clip, rows):
    from PIL import Image, ImageDraw
    from video44 import fit, verdict
    base = Image.new("RGB", (1280, 720), "#101b2b")
    d = ImageDraw.Draw(base)
    fit(d, (20, 24), 466, clip["key"]+"    "+clip["title"], 23)
    fit(d, (1260, 24), 405, "U4.7    ·    冻结 U4.6.8    /    第 1 位置", 17, "#c7d6eb", "rm", False)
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
    from src.kinematics import Kinematics
    from src.robot import load
    a,b=[archives(U/'paired'/m/'eval') for m in ('original','repaired')]
    for d,p,s,audit,h in (a,b):
        assert all(s[k]==v for k,v in protocol(d.parent).items())
    assert list(a[1])==list(b[1]) and a[2]['model']==b[2]['model']
    proof=dict(hashes=b[4],baseline=a[4],models=[a[2]['model'],b[2]['model']],fps=30,resolution=[1280,720],audio=False,timeline=[])
    fk=Kinematics(load())
    cuts=[]
    start=0
    for k in args.clips:
        ref,old,sa=film.load_take(*[a[0],k,a[1],a[2],a[3],fk])
        fixed,new,sb=film.load_take(b[0],k,b[1],b[2],b[3],fk)
        assert sa['slot']==sb['slot'] and sa['origin']==sb['origin']
        for v,src,label in [(old,a,'原版实测'),(new,b,'修复实测')]:
            v['label']=label+'   ·   '+str(sum(src[2]['items'][k]['outcomes']))+'/16'
        ref['label']='原始参考'
        fixed['label']='物理修复参考'
        rows=[ref,fixed,old,new]
        camera,pan=film.frame_camera(rows,4)
        entry=dict(key=k,title=a[1][k]['name'],camera=camera,start=start,frames=ref['planned'],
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
    items=read(U/'paired/original/eval/plan.json')
    ids=[k for k,v in items.items() if (v['group']=='added')==(split=='train')]
    assert len(ids)==(12 if split=='train' else 10)
    
    args=SimpleNamespace(run=U/'paired/repaired/eval',source=False,folder=U/('render_'+split),
        video=film.MEDIA/'Anon_H1_U470'/(split+'.mp4'),clips=ids)
    with patch.object(film,'title',title):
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
