"""Render each measured frame once from the same viewpoint. No synthetic hold or interpolation."""
from pathlib import Path
import sys,os,subprocess,json,hashlib,traceback

root=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(root),str(root/'source/pmx_prototype')]
fixed='--fixed' in sys.argv[2:]
run=root/'output/mimicnow_h1'/('U43danceFix' if fixed else 'U43dance')
refs=run/'inputs' if fixed else run.parent/'U3dance_v2'
assert sys.argv[1].isidentifier()
out=run/sys.argv[1]
out.mkdir(exist_ok=False)
(out/'pid.txt').write_text(str(os.getpid()))
from source.pmx_prototype.ffmpeg_path import find_ffmpeg
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'width':640,'height':640,'renderer':'RaytracedLighting','anti_aliasing':1,
                   'extra_args':['--/app/asyncRendering=false']})
import numpy as np
import omni.usd
from pxr import Gf, UsdGeom, UsdLux
from omni.kit.viewport.utility import get_active_viewport
from source.pmx_prototype.runtime.physical_character import SkinBridge
from source.train_workflow.utils.media.viewport_avi_recorder import _capture_viewport_rgb
from source.pmx_prototype.runtime.character_appearance import DefaultCharacterLook
from src.dual_skin import SharedPose
from src.motion_library import digest


def read(f):
    return json.loads(f.read_text(encoding='utf8'))


def main():
    audit=read(run/'audit.json')
    assert digest(refs/'manifest.json')==audit['manifest']
    bank=read(refs/'manifest.json')
    with np.load(run/'U43/main/actual.npz') as z:
        names=z['names'].tolist()
    clips={}
    def align(z):
        src=z['names'].tolist()
        assert set(names)==set(src) and len(set(src))==len(src)==35
        return z['poses'][:,[src.index(n) for n in names]]
    for key,m in bank.items():
        assert digest(refs/(key+'.npz'))==m['hash']
        with np.load(refs/(key+'.npz')) as z:
            clips[key]={'ref':align(z)[1:]}
    for v in ('U3','U42','U43'):
        base=run/v/'main'
        proof=audit['runs']['main'][v]
        assert digest(base/'actual.npz')==proof['actual'] and digest(base/'result.json')==proof['result']
        with np.load(base/'actual.npz') as z:
            actual=align(z)
        for k,m in read(base/'result.json')['metrics'].items():
            a=m['start']
            clips[k][v]=actual[a:a+m['steps']]
    manifest=json.loads((root/'output/anon_physical_v4_plagenhoef_female_v1/manifest.json').read_text(encoding='utf8'))
    cfg=root/'experiments/mimicnow_h1/configs'
    robot=json.loads((cfg/'anon_v4.json').read_text())
    for n,b in robot['bodies'].items():
        x,y,z=b['rest']
        manifest['links'][n]['origin']=[y,-x,z-manifest['lift']]
    context=omni.usd.get_context()
    context.new_stage()
    stage=context.get_stage()
    UsdGeom.SetStageUpAxis(stage,'Z')
    UsdGeom.SetStageMetersPerUnit(stage,1.)
    floor = UsdGeom.Mesh.Define(stage, '/World/Floor')
    floor.CreatePointsAttr([(-30, -30, -.006), (30, -30, -.006), (30, 30, -.006), (-30, 30, -.006)])
    floor.CreateFaceVertexCountsAttr([4]); floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    floor.CreateSubdivisionSchemeAttr('none'); floor.CreateDisplayColorAttr([(.24, .28, .32)])
    grid = UsdGeom.BasisCurves.Define(stage, '/World/Grid')
    points = []
    for x in range(-20, 21):
        points.extend([(x, -20, -.003), (x, 20, -.003), (-20, x, -.003), (20, x, -.003)])
    grid.CreatePointsAttr(points); grid.CreateCurveVertexCountsAttr([2]*(len(points)//2))
    grid.CreateTypeAttr('linear'); grid.CreateWidthsAttr([.006]); grid.SetWidthsInterpolation('constant')
    grid.CreateDisplayColorAttr([(.4, .46, .5)])

    rig='/World/Anon'
    stage.DefinePrim(rig).GetReferences().AddReference((cfg/'anon_h1_symmetric.usda').as_posix())
    for branch in ('Bodies','Joints'):
        stage.GetPrimAtPath(rig+'/'+branch).SetActive(False)
    bridge=SkinBridge(stage,dict(manifest,root=rig),names)
    look=DefaultCharacterLook(stage,character_root=rig+'/Visual')
    actor=SharedPose([bridge])
    camera=UsdGeom.Camera.Define(stage,'/World/Camera')
    camera.CreateHorizontalApertureAttr(36.)
    camera.CreateVerticalApertureAttr(36.)
    # Keep all actors in the same world frame, including the last unstable steps.
    camera.CreateFocalLengthAttr(228.)
    camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(6.,-16.,2.20),Gf.Vec3d(0,0,.92),Gf.Vec3d(0,0,1)).GetInverse())
    vp=get_active_viewport()
    vp.camera_path='/World/Camera'
    vp.set_texture_resolution((640,640))
    actor.update(clips['D01']['ref'][0])
    look.update(0)
    for _ in range(35):
        app.update()
    vp.camera_path='/World/Camera'
    proof=dict(script=digest(Path(__file__)),audit=digest(run/'audit.json'),frames=0,clips={})
    for key,tracks in clips.items():
        proof['clips'][key]={}
        for tag,poses in tracks.items():
            assert len(poses)>0 and np.isfinite(poses).all()
            movie=out/(key+'_'+tag+'.mkv')
            p=subprocess.Popen([find_ffmpeg(),'-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','640x640',
                                '-r','30','-i','pipe:0','-c:v','libx264rgb','-qp','0','-preset','ultrafast',
                                '-threads','4',str(movie)],stdin=subprocess.PIPE)
            check=hashlib.sha256()
            try:
                for i,pose in enumerate(poses):
                    actor.update(pose)
                    look.update(i)
                    for _ in range(6 if i==0 else 1):
                        app.update()
                    for attempt in range(8):
                        img=_capture_viewport_rgb()
                        if img is not None and img.shape==(640,640,3):
                            break
                        for _ in range(6):
                            app.update()
                    else:
                        raise RuntimeError('Expected a 640 by 640 viewport')
                    raw=img.tobytes()
                    check.update(raw)
                    p.stdin.write(raw)
            finally:
                p.stdin.close()
                code=p.wait()
            assert code==0
            proof['clips'][key][tag]=dict(name=movie.name,count=len(poses),sha256=digest(movie),rgb_sha256=check.hexdigest())
            proof['frames']+=len(poses)
            print('RENDER',key,tag,len(poses),proof['frames'],flush=True)
    (out/'render.json').write_text(json.dumps(proof,indent=2),encoding='utf8')


code=1
try:
    main()
    code=0
except BaseException:
    traceback.print_exc()
finally:
    app.close(exit_code=code)
