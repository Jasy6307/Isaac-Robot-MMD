"""Render 20 QA-reviewed samples per partition. Every clip is also in the WebGL viewer."""
from eval46 import W,OUT,plan,protocol,read,sys,patch,digest
import c1_movie as replay
from types import SimpleNamespace
import os,traceback
def main():
    split=sys.argv[1]
    ids=read(W/'cuts.json')[split]
    assert len(set(ids))==20 and all(k.startswith(split+'_') for k in ids)
    film=replay.film
    args=SimpleNamespace(run=OUT,source=False,folder=W/('render_'+split),
        video=film.MEDIA/'Anon_H1_U46'/(split+'.mp4'),clips=ids)
    with patch.object(replay,'selection',plan),patch.object(replay,'protocol',protocol),patch.object(film,'title',replay.title):
        if '--check' in sys.argv:return film.check(replay.prepare(args,split))
        assert not args.video.exists()
        args.folder.mkdir()
        (args.folder/'pid.txt').write_text(str(os.getpid()))
        sys.path[:0]=[str(film.ROOT),str(film.ROOT/'source/pmx_prototype')]
        from isaacsim import SimulationApp
        app=SimulationApp(dict(headless=True,width=1280,height=720,renderer='RaytracedLighting',anti_aliasing=1,extra_args=['--/app/asyncRendering=false']))
        rc=1
        try:
            data=replay.prepare(args,split)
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
