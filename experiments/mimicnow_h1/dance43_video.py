"""Compose a silent three-policy comparison and reference replay from lossless Isaac frames."""
from pathlib import Path
import json
import hashlib
import subprocess
import sys

import numpy as np
import torch
from PIL import Image,ImageDraw,ImageFont
from night import ROOT,RUNS,find_ffmpeg
from src.motion_library import digest
from u41_report import verify_movie

fixed='--fixed' in sys.argv[1:]
baseline=RUNS/'U43dance'
run=RUNS/'U43danceFix' if fixed else baseline
refs=run/'inputs' if fixed else RUNS/'U3dance_v2'
media=ROOT/'media/recordings'
take=run/'render'
ff=find_ffmpeg()
names={'ref':'重定向参考','U3':'U3','U42':'U4.2','U43':'U4.3'}
palette={'ref':'#e3c28e','U3':'#b0c4fa','U42':'#e5be88','U43':'#60ead1'}
main=('#101a2b','#152239','#192a42')
versions=['U3','U42','U43']
layouts={'reference':['ref','U43'],'compare':versions,'slow':versions}
if fixed:
    names.update(ref='修复参考',old_ref='原参考',old_U43='修复前',new_U43='修复后')
    palette.update(old_ref='#b0c4fa',old_U43='#b0c4fa',new_U43=palette['U43'])
    layouts.update(targets=['old_ref','ref'],before=['old_U43','new_U43'])
keys=['D01','D02','D03','D04']
def read(f):
    return json.loads(f.read_text(encoding='utf8'))


def font(px,bold=False):
    return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',px)
title=font(25,True)
head=font(21,True)
text=font(18)
small=font(16)
tiny=font(15)
def video_path(suffix):
    return media/('Anon_H1_U43_dance_'+('fixed_' if fixed else '')+suffix+'.mp4')


def load_frames(ref,folder=take):
    file=folder/ref['name']
    assert digest(file)==ref['sha256']
    raw=subprocess.run([ff,'-hide_banner','-v','error','-xerror','-i',str(file),'-pix_fmt','rgb24',
                        '-f','rawvideo','-'],capture_output=True,check=True).stdout
    assert hashlib.sha256(raw).hexdigest()==ref['rgb_sha256']
    return np.frombuffer(raw,np.uint8).reshape(ref['count'],640,640,3)


def labels(zone,side):
    return ('参考舞段' if zone else '参考保持') if side.endswith('ref') else ('舞段' if zone else '保持')


def frame(key,name,tracks,j,layout):
    sides=layouts[layout]
    half=layout=='slow'
    im=Image.new('RGB',(1280,720),main[0])
    d=ImageDraw.Draw(im)
    d.rounded_rectangle((20,14,85,47),7,fill='#283d58')
    d.text((53,30),key,font=head,fill='#e1edff',anchor='mm')
    d.text((100,29),name,font=title,fill='#f2f6fc',anchor='lm')
    d.text((629,30),('0.5×   /   ' if half else '1×   /   ')+('舞段' if j<=120 else '末帧保持')+
           f'    {j/30:.2f} s',font=head,fill='#bee7ec',anchor='mm')
    caption='ANON  H1     /     Isaac Sim     120 · 30 Hz'
    if fixed:
        caption={'targets':'参考动作对照   /   30 Hz','before':'同一 U4.3 权重   /   Isaac Sim'}.get(layout,'修复参考   /   Isaac Sim    120 · 30 Hz')
    d.text((1258,30),caption,font=small,fill='#c5d4e7',anchor='rm')
    for idx,v in enumerate(sides):
        a=int(round(idx*1280/len(sides)))
        b=int(round((idx+1)*1280/len(sides)))
        mid=(a+b)//2
        w=b-a
        t=tracks[v]
        last=len(t['pixels'])
        i=min(j,last)-1
        stopped=j>last
        color=palette[v]
        x=int(t['crop'][i]) if len(sides)==3 else 320
        source=t['pixels'][i,44:590,x-w//2:x-w//2+w]
        assert source.shape==(546,w,3)
        im.paste(Image.fromarray(source),(a,63))
        if idx:
            d.line((a,63,a,719),fill='#556678',width=2)
        d.rectangle((a,60,b-1,63),fill=color)
        d.rounded_rectangle((a+13,76,a+130,108),6,fill='#152239')
        d.text((a+71,91),names[v],anchor='mm',font=head,fill=color)
        if stopped:
            d.rounded_rectangle((b-142,76,b-14,108),6,fill='#512c34')
            d.text((b-78,91),'终止后定格',font=text,fill='#ffd2c5',anchor='mm')
        left,right=a+22,b-22
        d.rounded_rectangle((left,627,right,633),3,fill='#334660')
        end=round(left+(right-left)*min(j,last)/180)
        d.rectangle((left,627,end,633),fill=('#fb9585' if stopped else color))
        boundary=round(left+(right-left)*2/3)
        d.line((boundary,624,boundary,636),fill='#f6f5e5',width=2)
        d.text((left,655),f'{min(j,last):03d} / 180 步',font=head,fill='#edf2ff',anchor='lm')
        status=labels(j<=120,v)
        if stopped or (j==last and t.get('terminated')):
            status=f'{last/30:.2f} s  已终止'
        d.text((right,655),status,font=head,fill='#ffaf99' if '终止' in status else color,anchor='rm')
        if v.endswith('ref'):
            line=('修复参考' if fixed and v=='ref' else '原参考')+'   /   舞段 4 秒  +  末帧保持 2 秒'
        else:
            line=('终止帧' if stopped else '当前帧')+f"    关节 {t['q'][i]:.1f}°     骨盆偏差 {t['xy'][i]:.1f} cm"
        d.text((mid,693),line,font=small,fill='#bfd0e4',anchor='mm')
    return im


def main_run():
    audit=read(run/'audit.json')
    frames=read(take/'render.json')
    assert frames['audit']==digest(run/'audit.json')
    assert digest(refs/'manifest.json')==audit['manifest']
    assert digest(Path(__file__).with_name('dance43_render.py'))==frames['script']
    bank=read(refs/'manifest.json')
    proof=dict(audit=digest(run/'audit.json'),renders=digest(take/'render.json'),script=digest(Path(__file__)),
               videos={},pixels={})
    dests=list(layouts)
    if fixed:
        previous=read(baseline/'render/render.json')
        assert previous['audit']==digest(baseline/'audit.json')==audit['original_audit']
        proof['baseline_render']=digest(baseline/'render/render.json')
    timelines={k:[] for k in dests}
    counters={k:0 for k in dests}
    samples={k:[] for k in dests}
    enc={}
    assert not any(video_path(k).exists() for k in dests)
    try:
        for dest in dests:
            enc[dest]=subprocess.Popen([ff,'-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720',
                '-r','30','-i','pipe:0','-an','-c:v','libx264','-threads','4','-preset','veryfast','-crf','18',
                '-pix_fmt','yuv420p','-movflags','+faststart',str(video_path(dest))],stdin=subprocess.PIPE)
        for key in keys:
            tracks={}
            proof['pixels'][key]={}
            assert digest(refs/(key+'.npz'))==bank[key]['hash']
            with np.load(refs/(key+'.npz')) as z:
                x=z['x']
            for tag in ['ref']+versions:
                footage=load_frames(frames['clips'][key][tag])
                t=tracks[tag]=dict(pixels=footage)
                if tag=='ref':
                    assert len(footage)==180
                    continue
                plan=audit['runs']['main'][tag]
                folder=run/tag/'main'
                assert plan['result']==digest(folder/'result.json')
                raw=read(folder/'result.json')
                row=raw['metrics'][key]
                assert len(footage)==row['steps'] and row['trace']==digest(folder/(key+'.pt'))
                t['terminated']=row['terminated']
                measured=torch.load(folder/(key+'.pt'),weights_only=True,map_location='cpu')['s1'][:,0].numpy()
                t['xy']=np.linalg.norm(measured[:,:2]-x[1:len(measured)+1,:2],axis=1)*100
                t['q']=np.abs(np.rad2deg(measured[:,13:44]-x[1:len(measured)+1,18:49])).mean(1)
                # A fixed crop for a whole take. The camera never follows the body.
                with np.load(folder/'actual.npz') as poses:
                    points=poses['poses'][row['start']:row['start']+row['steps'],:,:3]
                horiz=(16*points[:,:,0]+6*points[:,:,1])/np.hypot(16,6)
                depth=np.hypot(16,6)+(16*points[:,:,1]-6*points[:,:,0])/np.hypot(16,6)
                pixel=320+640*228/36*horiz/depth
                lo,hi=float(pixel.min()),float(pixel.max())
                c=int(round(np.clip((hi+lo)/2,218,422)))
                t['crop']=np.full(len(footage),c)
                proof['pixels'][key][tag]=dict(lo=lo,hi=hi,center=c,margin=min(213+lo-c,213+c-hi))
            if fixed:
                # Reuse only the hash-checked lossless original takes, aligned by control step.
                raw=read(baseline/'U43/main/result.json')['metrics'][key]
                past=baseline/'U43/main'/(key+'.pt')
                assert digest(past)==raw['trace']
                orig=RUNS/'U3dance_v2'/(key+'.npz')
                assert digest(orig)==bank[key]['original_hash']
                with np.load(orig) as z:
                    x0=z['x']
                state=torch.load(past,weights_only=True,map_location='cpu')['s1'][:,0].numpy()
                n=len(state)
                frames0=previous['clips'][key]
                tracks['old_ref']=dict(pixels=load_frames(frames0['ref'],baseline/'render'))
                tracks['old_U43']=dict(pixels=load_frames(frames0['U43'],baseline/'render'),
                    terminated=raw['terminated'],xy=np.linalg.norm(state[:,:2]-x0[1:n+1,:2],axis=1)*100,
                    q=np.abs(np.rad2deg(state[:,13:44]-x0[1:n+1,18:49])).mean(1))
                assert len(tracks['old_U43']['pixels'])==n==raw['steps'] and len(tracks['old_ref']['pixels'])==180
                tracks['new_U43']=tracks['U43']
            print(key,proof['pixels'][key],flush=True)
            for dest in dests:
                versions_shown=layouts[dest]
                real={tag:len(tracks[tag]['pixels']) for tag in versions_shown}
                limit=min(180,max(real.values())+12) if dest=='slow' else 180
                rate=2 if dest=='slow' else 1
                start=counters[dest]
                timelines[dest].append(dict(key=key,start=start,steps=limit,repeat=rate,real=real))
                indices=[10,min(30,limit),limit]
                samples[dest].extend(start+(value-1)*rate for value in indices)
                for j in range(1,limit+1):
                    raw=frame(key,bank[key]['name'],tracks,j,dest).tobytes()
                    enc[dest].stdin.write(raw*rate)
                    counters[dest]+=rate
    finally:
        for stream in enc.values():
            stream.stdin.close()
        codes=[stream.wait() for stream in enc.values()]
        assert not any(codes)
    for dest in dests:
        video=video_path(dest)
        sheets=verify_movie(video,counters[dest],samples[dest],run,dest)
        proof['videos'][dest]=dict(file=str(video),frames=counters[dest],sha256=digest(video),samples=samples[dest],
                                    sheets=sheets,timeline=timelines[dest])
        print('VERIFIED',video,counters[dest])
    (run/'videos.json').write_text(json.dumps(proof,indent=2),encoding='utf8')


if __name__=='__main__':
    main_run()
