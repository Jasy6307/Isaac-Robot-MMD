"""C1 measured reference/rollout replay using the shared H1 renderer."""
from c1 import os,sys,traceback,read,digest,patch,protocol,selection
from types import SimpleNamespace
import movie443 as film
from movie443 import WIDTH,HOLD,COLORS
def title(clip, rows):
    from PIL import Image, ImageDraw
    from video44 import fit, verdict
    base = Image.new("RGB", (1280, 720), "#101b2b")
    d = ImageDraw.Draw(base)
    fit(d, (20, 24), 466, clip["key"]+"    "+clip["title"], 23)
    fit(d, (1260, 24), 405, "C1    ·    冻结 L    /    首次实测   120 / 30 Hz", 17, "#c7d6eb", "rm", False)
    width = WIDTH // len(rows)
    for j, r in enumerate(rows):
        a, b = j*width, (j+1)*width
        d.rectangle((a, 47, b-1, 85), fill="#1b2b43")
        color = COLORS[j]
        d.rectangle((a, 83, b-1, 85), fill=color)
        if r["kind"] == "actual":
            row = r["row"]
            left = {"old":"历史", "fix":"修复", "raw":"初版", "new":"新版"}.get(r["key"].partition("_")[0], "")
            fit(d, (a+14, 64), width-115, f"{left}实测  ·  C1", 18, color)
            fit(d, (b-14, 64), 84, verdict(row), 17, "#8bf1cc" if row["passed"] else "#ffad9b", "rm")
        elif r["kind"] == "ref":
            fit(d, (a+14, 64), width-28, r["label"]+"   ·   "+r["key"], 18, color)
        else:
            fit(d, (a+14, 64), width-28, "重定向前    ·    18 个源点位", 18, color)
        d.rectangle((a+14, 626, b-14, 631), fill="#344763")
        if r["kind"] != "source":
            boundary = round(b-14-(width-28)*HOLD/r["planned"])
            d.line((boundary, 623, boundary, 634), fill="#fdf7de", width=2)
    return base



def prepare(args,split):
    from src.kinematics import Kinematics
    from src.robot import load
    from movie444 import archives
    folder,plan,s,a,h=archives(args.run)
    assert all(s[k]==v for k,v in protocol().items()) and selection(split)==plan
    proof=dict(hashes=h,model=s['model'],fps=30,resolution=[1280,720],audio=False,timeline=[])
    fk=Kinematics(load())
    cuts=[]
    start=0
    for k in args.clips:
        ref,act,_=film.load_take(folder,k,plan,s,a,fk)
        rows=[ref,act]
        camera,pan=film.frame_camera(rows,2)
        entry=dict(key=k,title=plan[k]['name'],camera=camera,start=start,frames=ref['planned'],
            columns=[dict(steps=len(r['poses']),kind=r['kind'],key=k) for r in rows])
        proof['timeline'].append(entry)
        cuts.append((entry,rows,pan))
        start+=entry['frames']
    proof['frames']=start
    return proof,cuts,fk.names

def record(folder,split,check,clips):
    ids=clips or (['novel_Y012','novel_Y018','novel_Y039'] if split=='novel' else ['fix_H06','new_N244','fresh_Z012'])
    assert len(set(ids))==len(ids) and set(ids)<=selection(split).keys()
    args=SimpleNamespace(run=folder/split,source=False,folder=folder/('render_'+split),
        video=folder/('C1_'+split+'.mp4'),clips=ids)
    with patch.object(film,'title',title):
        if check:return film.check(prepare(args,split))
        assert not args.video.exists()
        args.folder.mkdir()
        (args.folder/'pid.txt').write_text(str(os.getpid()))
        sys.path[:0]=[str(film.ROOT),str(film.ROOT/'source/pmx_prototype')]
        from isaacsim import SimulationApp
        app=SimulationApp(dict(headless=True,width=1280,height=720,renderer='RaytracedLighting',anti_aliasing=1,extra_args=['--/app/asyncRendering=false']))
        rc=1
        try:
            film.record(app,prepare(args,split),args)
            rc=0
        except Exception:traceback.print_exc()
        finally:app.close(exit_code=rc)
        raise SystemExit(rc)
