"""Twelve complete short trials selected before holdout scoring. No changed timing."""
from pathlib import Path
import json,re,subprocess
from night import RUNS,ROOT,find_ffmpeg
from u41_report import verify_movie
from src.motion_library import digest
GROUPS={'dev':['E01','E05','E06','P05'],'extra':['A01','A10','A17','B01'],'new':['H03','H06','H08','K08']}
folder=RUNS/'U43eval'
media=ROOT/'media/recordings'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def main():
    result=read(folder/'result.json')
    verified=read(folder/'verified.json')
    assert result['sha256']==verified['sha256']==digest(RUNS/'U43/U4.3.pt')
    ff=find_ffmpeg()
    movie=media/'Anon_H1_U43_focus.mp4'
    chapters=folder/'focus_chapters.txt'
    meta=[';FFMETADATA1','title=Anon H1 · U4.3 / 12 次完整试跑']
    sources=[]
    chain=[]
    info=[]
    samples=[]
    offset=0
    for index,(split,labels) in enumerate(GROUPS.items()):
        video=media/f'Anon_H1_U43_{split}.mp4'
        assert digest(video)==verified['videos'][split]['sha256']
        sources+=['-i',str(video)]
        cuts=[]
        end=0
        for k in labels:
            m=result['metrics'][k]
            a=m['video_start']
            n=m['planned']
            assert a>=end and m['video']==video.name
            end=a+n
            info.append(dict(key=k,name=m['name'],start=offset,length=n,passed=m['passed'],source=video.name,first=a))
            cuts.append(f'between(n,{a},{end-1})')
            samples.extend(offset+t for t in [10,n//2,n-2])
            name={'dev':'开发','extra':'扩充','new':'新动作'}[split]+' · '+k+' '+m['name']
            meta+=['[CHAPTER]','TIMEBASE=1/30','START='+str(offset),'END='+str(offset+n),'title='+name]
            offset+=n
        chain.append(f"[{index}:v]select='"+"+".join(cuts)+f"',setpts=N/(30*TB)[s{index}]")
    chain.append('[s0][s1][s2]concat=n=3:v=1:a=0[v]')
    graph=';'.join(chain)
    chapters.write_text('\n'.join(meta)+'\n',encoding='utf8')
    if not movie.exists():
        subprocess.run([ff,'-hide_banner','-loglevel','error','-n',*sources,'-f','ffmetadata','-i',str(chapters),
                        '-filter_complex',graph,'-map','[v]','-map_chapters','3','-map_metadata','3','-an','-r','30',
                        '-c:v','libx264','-threads','6','-preset','veryfast','-crf','17','-pix_fmt','yuv420p',
                        '-movflags','+faststart',str(movie)],check=True)
    sheets=verify_movie(movie,offset,samples,folder,'focus')
    test=subprocess.run([ff,'-xerror','-hide_banner','-nostats',*sources,'-i',str(movie),
                         '-filter_complex',graph+';[v][3:v]ssim=shortest=1[check]','-map','[check]','-f','null','-'],
                         capture_output=True,check=True)
    log=test.stderr.decode(errors='replace')
    sim=float(re.findall(r'All:([.0-9]+)',log)[-1])
    assert sim>.98 and len(re.findall(r'Chapter #3:',log))==12
    record=dict(checkpoint=result['sha256'],sha256=digest(movie),file=str(movie),frames=offset,sheets=sheets,
                ssim=sim,clips=info,recipe=digest(Path(__file__)))
    (folder/'focus.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf8')
    print(offset,'frames',sim,'SSIM',movie)
if __name__=='__main__':main()
