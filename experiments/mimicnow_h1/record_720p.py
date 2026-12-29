import sys, os, json, subprocess, traceback
from pathlib import Path
import argparse, time
parser=argparse.ArgumentParser(description="Render H1 L/T PhysX traces at 720p and 30 fps.")
parser.add_argument("--run",type=Path,required=True)
parser.add_argument("--out",type=Path,required=True)
parser.add_argument("--clips",nargs="+")
parser.add_argument("--dance-refs",type=Path,help="Show full dance reference beside the measured U3 prefix")
parser.add_argument("--mocap",choices=('CMU','100STYLE','dev','new','dev42','new42','dev43','new43','extra43','order43'),
                    help="U4.0 / U3 by source, U4.1 dev/new, U4.2 dev42/new42, U4.3 dev43/new43/extra43 or E05 order43 diagnostic")
parser.add_argument("--shared-432",action="store_true",help="Require U4.3.1 and U4.3.2 identical-action proof for measured standard clips")
parser.add_argument("--reference",action="store_true",help="Render D2 FK targets only, never policy output")
args=parser.parse_args()
root=Path(__file__).resolve().parents[2]
u41=args.mocap in ('dev','new')
u42=args.mocap in ('dev42','new42')
order43=args.mocap=='order43'
u43=args.mocap in ('dev43','new43','extra43','order43')
policy='U4.3' if u43 else 'U4.2' if u42 else 'U4.1' if u41 else 'U3'
if args.shared_432:
    if not u43 or order43:
        parser.error("--shared-432 requires dev43, new43 or extra43")
    policy='U4.3.1 / U4.3.2'
if args.mocap:
    refs={'dev':'U41refs','new':'U41blind','dev42':'U42refs','new42':'U42blind',
          'dev43':'U43dev','new43':'U43blind','extra43':'U43extra','order43':'U43eval'}.get(args.mocap,'U4refs')
    args.dance_refs=root/'output/mimicnow_h1'/refs
d=args.run.resolve()
mobile=(d/'library/library.json').is_file()
if args.reference and not mobile:
    parser.error("Reference display requires D2 data")
dst=args.out.resolve()
if dst.exists() or dst.suffix.lower()!=".mp4":
    raise ValueError("Choose a new MP4 output path")
tag=dst.stem
(d/(tag+'.pid')).write_text(str(os.getpid()))
sys.path[:0]=[str(root),str(root/'source/pmx_prototype')]
from source.pmx_prototype.ffmpeg_path import find_ffmpeg
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'width':1280,'height':720,'renderer':'RaytracedLighting','anti_aliasing':1,'extra_args':['--/app/asyncRendering=false']})
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import omni.usd
from pxr import Gf, UsdGeom, UsdLux
from omni.kit.viewport.utility import get_active_viewport
from source.pmx_prototype.runtime.physical_character import SkinBridge
from source.train_workflow.utils.media.viewport_avi_recorder import _capture_viewport_rgb



from source.pmx_prototype.runtime.character_appearance import DefaultCharacterLook

def main():
    if args.dance_refs:
        from hashlib import sha256
        assert not (args.reference or args.clips)
        if not args.mocap:data=np.load(d/'actual.npz')
        result=json.loads((d/'result.json').read_text(encoding='utf8'))
        if args.mocap=='dev42':
            refs_name=result.get('refs_folder','U42refs')
            assert refs_name in ('U42refs','U42smooth')
            args.dance_refs=root/'output/mimicnow_h1'/refs_name
        assert sha256(Path(result['checkpoint']).read_bytes()).hexdigest()==result['sha256']
        metrics=list(result['metrics'].values())
        if args.shared_432:
            verified=json.loads((d/'comparison.json').read_text(encoding='utf8'))
            assert verified['result_sha256']==sha256((d/'result.json').read_bytes()).hexdigest()
            assert not result['e05_only'] and len(metrics)==91
            assert verified['groups']['all']['equal_forward_steps']==sum(m['steps'] for m in metrics)
            for m in metrics:
                code=m['label']
                proof=result['proof'][code]
                assert proof['bitwise_equal_steps']==m['steps']
                assert proof['poses_sha256']==sha256((d/(code+'.npz')).read_bytes()).hexdigest()
        if order43:
            official=args.dance_refs/'result.json'
            assert sha256(official.read_bytes()).hexdigest()==result['official']
            old=json.loads(official.read_text(encoding='utf8'))
            assert old['sha256']==result['sha256'] and old['metrics']['E05']['passed']
            assert [m['label'] for m in metrics]==['E05-00']+[f'E05-F{i}' for i in range(1,5)]+[f'E05-{i:02d}' for i in range(1,13)]
            for m in metrics:
                assert m['ref_hash']==old['metrics']['E05']['ref_hash'] and m['video']==dst.name
                assert m['planned']==old['metrics']['E05']['planned'] and m['active_steps']==m['planned']-60
                assert 0<m['steps']<=m['planned'] and (m['terminated'] or m['steps']==m['planned'])
                for suffix,field in (('.npz','poses'),('.pt','trace')):
                    assert sha256((d/(m['label']+suffix)).read_bytes()).hexdigest()==m[field]
        elif args.mocap:
            manifest_file=args.dance_refs/'manifest.json'
            blind=args.mocap in ('new','new42','new43')
            assert sha256(manifest_file.read_bytes()).hexdigest()==result['blind_sha256' if blind else 'extra_sha256' if args.mocap=='extra43' else 'refs_sha256']
            if u41 or u42 or u43:
                split=json.loads(manifest_file.read_text(encoding='utf8'))
                if u43:
                    labels=sorted(split) if args.mocap=='extra43' else [f'{g}{i:02d}' for g in ('HK' if blind else 'CSDNEP')
                           for i in range(1,16 if g in 'CS' else 9 if g in 'HK' else 7)]
                    assert set(labels)==set(split)
                    assert len(labels)==(16 if blind else 21 if args.mocap=='extra43' else 54)
                elif u42:
                    # Match the planned video order, including the former held-out motions after S15.
                    labels=[f'{g}{i:02d}' for g in ('EP' if blind else 'CSDN')
                            for i in range(1,16 if g in 'CS' else 7)]
                    assert set(labels)==set(split)
                else:
                    labels=sorted(split)
                    assert len(labels)==(12 if blind else 30)
                    assert all(k[0] in ('DN' if blind else 'CS') for k in labels)
                metrics=[result['metrics'][k] for k in labels]
                for k,m in zip(labels,metrics):
                    assert m['label']==k and m['video']==dst.name and m['ref_hash']==split[k]['ref_hash']
                    assert m['active_steps']==split[k]['steps']==m['planned']-60
                    assert 0<m['steps']<=m['planned'] and (m['terminated'] or m['steps']==m['planned'])
            else:
                metrics=[m for m in metrics if m['label'][0]==('C' if args.mocap=='CMU' else 'S')]
                assert len(metrics)==15
        if args.mocap:
            from scipy.ndimage import gaussian_filter1d
            pans=[]
            error=[]
        pairs=[]
        starts=[]
        playback_names=None
        for m in metrics:
            starts.append(len(pairs))
            if args.mocap:
                assert m['video_start']==len(pairs)
                with np.load(d/(m['label']+'.npz')) as source:
                    src_names=source['names'].tolist()
                    if playback_names is None:
                        playback_names=src_names
                    # SkinBridge is created once per movie. FK and PhysX store
                    # the same links in different orders, so normalize every clip.
                    assert len(src_names)==len(set(src_names))==len(playback_names)
                    assert set(src_names)==set(playback_names)
                    remap=[src_names.index(n) for n in playback_names]
                    data={'names':np.asarray(playback_names),'poses':source['poses'][:,remap]}
            f=args.dance_refs/(('E05' if order43 else m['label'])+'.npz')
            assert sha256(f.read_bytes()).hexdigest()==(result['left'] if order43 else m['ref_hash'])
            ref=np.load(f)
            order=[ref['names'].tolist().index(n) for n in data['names']]
            target=ref['poses'][0 if order43 else 1:,order]
            if args.mocap:
                actual=data['poses'].astype('float64')
                pelvis=data['names'].tolist().index('pelvis')
                pan=gaussian_filter1d(target[:,pelvis,:2],6,axis=0,mode='nearest')
                pans.extend(pan)
                gap=np.linalg.norm(target[:len(actual),pelvis,:2]-actual[:,pelvis,:2],axis=1)
                error.extend(np.pad(gap,(0,len(target)-len(actual)),mode='edge'))
                target[:,:,:2]-=pan[:,None]
                # Split-screen tracking: follow the simulated figure as it departs
                # the target window. Never change local transforms or displayed error.
                offset=actual[:,:,:2]-pan[:len(actual),None]
                centre=(offset.max(1)+offset.min(1))*.5
                lo=offset.max(1)-[.93,.85]
                hi=offset.min(1)+[.93,.85]
                correction=gaussian_filter1d(centre-np.clip(centre,-.27,.27),2,axis=0,mode='nearest')
                actual[:,:,:2]=offset-np.clip(correction,lo,hi)[:,None,:]
            else:
                actual=data['poses'][m['start']:m['start']+m['steps']]
            assert len(target)==m['planned'] and len(actual)==m['steps']>0
            pairs.extend((p,actual[min(j,len(actual)-1)]) for j,p in enumerate(target))
        poses=np.asarray(pairs)
        assert np.isfinite(poses).all()
    elif mobile:
        data=np.load(d/('reference.npz' if args.reference else 'actual.npz'))
        poses=data['poses']
    else:
        data=np.load(d/'L/actual.npz')
        poses=np.concatenate([data['poses'],np.load(d/'T/actual.npz')['poses']])
        assert np.array_equal(data['names'],np.load(d/'T/actual.npz')['names'])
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
    if args.mocap:grid_offset=grid.AddTranslateOp()

    views=[]
    wide=bool(args.dance_refs) or (mobile and not args.reference)
    for name,x,angle in [('Front',-1.12 if wide else -.83,5.4),('Side',1.1 if wide else .96,-65.)]:
        if args.mocap:x=1.35 if x>0 else -1.35
        path='/World/'+name
        xf=UsdGeom.Xform.Define(stage,path)
        xf.AddTranslateOp().Set(Gf.Vec3d(x,0,0))
        xf.AddRotateZOp().Set(0 if args.mocap else (7 if x<0 else -7) if args.dance_refs else angle)
        rig=path+'/Anon'
        stage.DefinePrim(rig).GetReferences().AddReference((cfg/'anon_h1_symmetric.usda').as_posix())
        for branch in ('Bodies','Joints'):
            stage.GetPrimAtPath(rig+'/'+branch).SetActive(False)
        views.append((SkinBridge(stage,dict(manifest,root=rig),data['names']),DefaultCharacterLook(stage,character_root=rig+'/Visual')))
    camera=UsdGeom.Camera.Define(stage,'/World/Camera')
    camera.CreateHorizontalApertureAttr(36.)
    camera.CreateVerticalApertureAttr(20.25)
    camera.CreateFocalLengthAttr(57. if wide else (77. if mobile else 87.))
    camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(0,-8.8,1.23),Gf.Vec3d(0,0,.831),Gf.Vec3d(0,0,1)).GetInverse())
    vp=get_active_viewport()
    vp.camera_path='/World/Camera'
    vp.set_texture_resolution((1280,720))
    from src.dual_skin import SharedPose
    shared=SharedPose([bridge for bridge,_ in views])
    separate=[SharedPose([bridge]) for bridge,_ in views]
    def publish(i):
        if args.mocap:grid_offset.Set(Gf.Vec3d(-float(pans[i][0]),-float(pans[i][1]),0.))
        if args.dance_refs:
            for side,pose in zip(separate,poses[i]):side.update(pose)
        else:
            shared.update(poses[i])
        for _,look in views:
            look.update(i)
    publish(0)
    for _ in range(30):app.update()
    vp.camera_path='/World/Camera'
    title=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',21)
    small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16)
    if args.dance_refs:
        labels=[m['name'] for m in metrics]
    elif mobile:
        file='reference.json' if args.reference else 'result.json'
        metrics=list(json.loads((d/file).read_text(encoding='utf8'))['metrics'].values())
        starts=[m['start'] for m in metrics]
        labels=[m['name'] for m in metrics]
        assert sum(m['steps'] for m in metrics)==len(poses)
    else:
        metrics=[]
        offset=0
        for series,path in [('L','L/result.json'),('T','T/scores.json')]:
            for k,m in json.loads((d/path).read_text())['metrics'].items():
                m.update(start=offset,label=series+k)
                metrics.append(m)
                offset+=m['steps']
        assert offset==len(poses)
    
        starts=[m['start'] for m in metrics]
        labels=['自然站立','双臂前举与放下','左右挥手与转头','下蹲起立','左右重心转移','原地交替踏步','30° 浅蹲','75° 深蹲','连续三次下蹲','1.5 倍速踏步','连续十步','下蹲 + 双臂前举','踏步 + 左右挥手','站立 → 下蹲 → 踏步 → 站立']
    if args.clips:
        by_name={m['label']:(m,name) for m,name in zip(metrics,labels)}
        metrics,labels=zip(*(by_name[k] for k in args.clips))
        poses=np.concatenate([poses[m['start']:m['start']+m['steps']] for m in metrics])
        starts=np.cumsum([0]+[m['steps'] for m in metrics[:-1]]).tolist()
        for start,m in zip(starts,metrics):
            m['start']=start
    (d/(tag+'_timeline.json')).write_text(json.dumps([dict(m,video_start=int(t)) for m,t in zip(metrics,starts)],indent=2))
    name=policy+'.pt' if args.dance_refs else 'FK' if args.reference else Path(json.loads((d/('result.json' if mobile else 'L/result.json')).read_text(encoding='utf8'))['checkpoint']).name
    support={}
    if mobile and not args.reference and (name.endswith('_support.pt') or name in ('U1.pt','U2.pt','U3.pt')):
        import torch
        for m in metrics:
            trace=torch.load(d/(m['label']+'.pt'),weights_only=True,map_location='cpu')
            contact=trace['contact'][:,0,:,:,2].mean(1).numpy()>5
            height=trace['sole'][:,0,:,:,2].amin(-1).numpy()
            assert len(height)==len(contact)==m['steps']
            support[m['label']]=(contact,height)
    def frame(i):
        publish(i)
        app.update()
        for attempt in range(6):
            rgb=_capture_viewport_rgb()
            if rgb is not None and rgb.shape==(720,1280,3):
                break
            for _ in range(8):app.update()
        else:
            raise RuntimeError(f'No 720p viewport at frame {i}')
        im=Image.fromarray(rgb)
        draw=ImageDraw.Draw(im)
        k=sum(i>=v for v in starts)-1
        m=metrics[k]
        start=starts[k]
        if args.dance_refs:
            j=i-start+1
            stopped=j>m['steps']
            if args.mocap:
                draw.rectangle((0,0,1279,49),fill='#111d31')
                draw.text((20,25),m['label']+'    '+labels[k],font=title,anchor='lm',fill='white')
                cmu=m['label'][0] in 'CDEAH' if u41 or u42 or u43 else args.mocap=='CMU'
                credit='CMU Graphics Lab    /    NSF EIA-0196217' if cmu else '100STYLE   /   Ian Mason   /   CC BY 4.0'
                draw.text((1260,25),credit,font=small,anchor='rm',fill='#ccdcf4')
                banner='ANON   /   Isaac Sim   120 / 30 Hz   ·   两版输出一致' if args.shared_432 else f'ANON    /    {policy}     ·     Isaac Sim    120 / 30 Hz    ·    分屏跟拍'
                draw.text((640,25),banner,font=small,anchor='mm',fill='#d6e3fc')
                draw.line((640,50,640,663),fill='#8591a4',width=1)
                draw.rectangle((0,664,1279,719),fill='#111d31')
                draw.rectangle((0,664,int(639*j/m['planned']),667),fill='#88beff')
                draw.rectangle((641,664,641+int(638*min(j,m['steps'])/m['planned']),667),fill='#ffb17a' if stopped else '#71e6be')
                status='已终止 · 定格' if stopped else '实测'
                if j==m['planned'] and not stopped:status='通过' if m['passed'] else '完成 · 未达标'
                if order43:
                    draw.text((320,692),f"首次验收 · 通过    {j/30:.2f} s    "+('动作' if j<=m['active_steps'] else '末帧保持'),font=title,anchor='mm',fill='#bdddfd')
                    gap=f"两次骨盆相差 {100*error[i]:.1f} cm" if not stopped else '未再采样'
                    draw.text((960,692),f"复核 {status}    {min(j,m['steps'])/30:.2f} s    "+gap,font=title,anchor='mm',fill='#ffb17a' if stopped else '#90efd1')
                    return im
                draw.text((320,692),f"重定向参考    {j/30:.2f} s    "+('动作' if j<=m['active_steps'] else '末帧保持'),font=title,anchor='mm',fill='#bdddfd')
                draw.text((960,692),f"{policy} {status}    {min(j,m['steps'])/30:.2f} s    骨盆水平偏差 {100*error[i]:.1f} cm",font=title,anchor='mm',fill='#ffb17a' if stopped else '#90efd1')
                return im
            draw.rectangle((0,0,1279,49),fill='#141b2a')
            draw.text((22,24),m['label']+'    '+labels[k],font=title,anchor='lm',fill='white')
            draw.text((1255,24),'Anon   /   U3     ·     Isaac Sim     ·     120 / 30 Hz',font=small,anchor='rm',fill='#c9dcfa')
            draw.line((640,50,640,668),fill='#8894a5',width=1)
            draw.rectangle((0,667,1279,719),fill='#141b2a')
            draw.rectangle((0,667,int(1279*j/m['planned']),670),fill='#f49fc4')
            draw.text((320,693),f"重定向参考    {j/30:.2f} s    "+('舞段' if j<=120 else '末帧保持'),font=title,anchor='mm',fill='#bdddfd')
            right=f"U3 实测    {min(j,m['steps'])/30:.2f} s"
            if stopped:right+='    已终止 · 定格'
            draw.text((960,693),right,font=title,anchor='mm',fill='#ffab91' if stopped else '#90efd1')
            return im
        stop=start+m['steps']
        label=labels[k]
        status='参考动作 · 仅运动学' if args.reference else ('提前终止' if m['terminated'] else ('通过' if m['passed'] else '未达标'))
        draw.rectangle((0,0,1279,46),fill='#141b2a')
        draw.text((24,8),m['label']+'   '+label,fill='#fff5fa',font=title)
        draw.text((640,23),status,anchor='mm',fill='#91caff' if args.reference else ('#94efc8' if m['passed'] else '#ffbd82'),font=title)
        draw.text((1253,23),f'ANON    /    {name}    ·    Isaac Sim    ·    120 / 30 Hz',font=small,anchor='rm',fill='#cbd7ed')
        draw.rectangle((0,683,1279,719),fill='#141b2a')
        draw.rectangle((0,683,round(1279*(i-start+1)/(stop-start)),686),fill='#f797b4')
        for x,s in [(357,'正面'),(927,'侧前方')]:
            draw.text((x,701),s,font=small,anchor='mm',fill='white')
        draw.text((35,701),f'{(i-start+1)/30:05.2f} s',font=small,anchor='lm',fill='#e4eafa')
        state='末帧保持' if i>=start+m['planned']-60 else ('目标轨迹' if args.reference else '策略执行')
        if mobile and not args.reference:
            state=f"PhysX 实测    {i-start+1} / {m['planned']} 帧"
        if label and m['label'] in support:
            contact,height=support[m['label']]
            j=i-start
            def foot(side):
                if contact[j,side]:return '触地'
                return f'净空 {height[j,side]*100:.1f} cm'
            draw.text((640,701),f'左 {foot(0)}     右 {foot(1)}',anchor='mm',font=small,fill='#a8e4ed')
            if not m['passed']:
                reasons={'termination':'提前终止','support':'支撑','events':'摆动或着地','placement':'落点','heading':'朝向','tracking':'跟踪','finish':'收尾'}
                reason='未通过 · '+' / '.join(reasons.get(x,x) for x in m['fail'])
                draw.rectangle((0,47,1279,75),fill='#452833')
                draw.text((640,61),reason,anchor='mm',font=small,fill='#ffdcc7')
        draw.text((1253,701),state,anchor='rm',font=small,fill='#ffbbd0')
        return im
    start_time=time.monotonic()
    with open(d/(tag+'_encode.log'),'wb') as log:
        enc=subprocess.Popen([find_ffmpeg(),'-n','-hide_banner','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','30','-i','pipe:0','-c:v','libx264','-threads','6','-preset','veryfast','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(dst)],stdin=subprocess.PIPE,stderr=log)
        try:
            for i in range(len(poses)):
                if i in starts:
                    publish(i)
                    for _ in range(4):app.update()
                im=frame(i)
                enc.stdin.write(im.tobytes())
                if i%75==0:print('VIDEO',i,flush=True)
        finally:
            enc.stdin.close()
            code=enc.wait()
        assert code==0
    seconds=time.monotonic()-start_time
    print('COMPLETE',dst,len(poses),seconds,len(poses)/seconds,flush=True)
code=0
try: main()
except BaseException:
    traceback.print_exc()
    code=1
finally:app.close(exit_code=code)
