"""Render only measured U4.3.1 and U4.3.2 dance poses, in the archived U4.3 camera."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np


root = Path(__file__).resolve().parents[2]
run = root / 'output/mimicnow_h1/U432dance'
archive = run.parent / 'U43danceFix'
keys = ('D01', 'D02', 'D03', 'D04')
versions = ('U43', 'U431', 'U432')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, context):
    if not ok:
        raise ValueError(context)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def inputs(folder):
    """Validate both the reused take and the two new takes before launching Kit."""
    audit = read(folder / 'audit.json')
    refs = archive / 'inputs'
    bank = read(refs / 'manifest.json')
    previous = read(archive / 'audit.json')
    require(set(bank) == set(keys) and digest(refs / 'manifest.json') == audit['manifest'] == previous['manifest'],
            'Expected the four repaired dance references')
    for k in keys:
        require(digest(refs / (k + '.npz')) == bank[k]['hash'], f'{k} reference changed')
    plans = audit['runs']['main']
    original = previous['runs']['main']['U43']
    require(all(plans['U43'][field] == original[field] for field in ('actual', 'result')), 'U4.3 archive mismatch')
    with np.load(archive / 'U43/main/actual.npz') as z:
        names = z['names'].tolist()
    require(len(set(names)) == len(names) == 35, 'Expected 35 distinct H1 links')
    clips = {k: {} for k in keys}
    for tag in versions:
        base = (archive if tag == 'U43' else folder) / tag / 'main'
        proof = plans[tag]
        result = read(base / 'result.json')
        require(digest(base / 'actual.npz') == proof['actual'] and digest(base / 'result.json') == proof['result'],
                f'{tag} evaluation changed')
        require(set(result['metrics']) == set(proof['items']) == set(keys), f'{tag} trial IDs')
        with np.load(base / 'actual.npz') as z:
            src = z['names'].tolist()
            require(len(src) == 35 and set(src) == set(names), f'{tag} incompatible links')
            actual = z['poses'][:, [src.index(n) for n in names]]
        require(actual.shape[1:] == (35, 7) and np.isfinite(actual).all(), f'{tag} invalid poses')
        offset = 0
        for k in keys:
            row, item = result['metrics'][k], proof['items'][k]
            count = item['steps']
            require(row['label'] == k and row['ref_hash'] == bank[k]['hash'] and
                    row['trace'] == item['sha256'] == digest(base / (k + '.pt')), f'{tag} {k} trace mismatch')
            require(row['start'] == offset == item.get('start', offset) and
                    all(item[field] == row[field] for field in ('steps', 'planned', 'terminated', 'passed')) and
                    0 < count <= 180 == row['planned'] and row['active_steps'] == 120 and
                    (row['terminated'] or count == 180), f'{tag} {k} invalid timeline')
            clips[k][tag] = actual[offset:offset+count]
            offset += count
        require(offset == len(actual), f'{tag} cumulative pose count mismatch')
    return audit, bank, names, clips


def render(app, names, clips, out):
    from source.pmx_prototype.ffmpeg_path import find_ffmpeg
    import omni.usd
    from pxr import Gf, UsdGeom
    from omni.kit.viewport.utility import get_active_viewport
    from source.pmx_prototype.runtime.physical_character import SkinBridge
    from source.train_workflow.utils.media.viewport_avi_recorder import _capture_viewport_rgb
    from source.pmx_prototype.runtime.character_appearance import DefaultCharacterLook
    from src.dual_skin import SharedPose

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
    actor.update(clips['D01']['U431'][0])
    look.update(0)
    for _ in range(35):
        app.update()
    vp.camera_path='/World/Camera'
    proof=dict(script=digest(Path(__file__)),audit=digest(run/'audit.json'),frames=0,clips={})
    for key,tracks in clips.items():
        proof['clips'][key]={}
        for tag in versions[1:]:
            poses=tracks[tag]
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
            require(code==0, f'Lossless video encoder failed: {movie}')
            proof['clips'][key][tag]=dict(name=movie.name,count=len(poses),sha256=digest(movie),rgb_sha256=check.hexdigest())
            proof['frames']+=len(poses)
            print('RENDER',key,tag,len(poses),proof['frames'],flush=True)
    require(proof['audit'] == digest(run/'audit.json'), 'Audit changed while rendering')
    (out/'render.json').write_text(json.dumps(proof,indent=2),encoding='utf8')



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', default='render', help='New directory under U432dance')
    args = parser.parse_args()
    require(args.directory.isidentifier(), 'Choose a new local directory name')
    out = run / args.directory
    _, _, names, clips = inputs(run)
    out.mkdir(exist_ok=False)
    (out / 'pid.txt').write_text(str(os.getpid()))
    sys.path[:0] = [str(root), str(root / 'source/pmx_prototype')]
    from isaacsim import SimulationApp
    app = SimulationApp({'headless':True, 'width':640, 'height':640, 'renderer':'RaytracedLighting',
                         'anti_aliasing':1, 'extra_args':['--/app/asyncRendering=false']})
    code = 1
    try:
        render(app, names, clips, out)
        code = 0
    except BaseException:
        traceback.print_exc()
    finally:
        app.close(exit_code=code)


if __name__ == '__main__':
    main()
