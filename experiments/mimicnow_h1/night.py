"""Serial D2 training, independent evaluation, measured 720p recording and log."""
import argparse,datetime,json,os,subprocess,sys,time
from pathlib import Path
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
RUNS=ROOT/'output/mimicnow_h1'
DOC=BASE/'11-support.md'
sys.path.insert(0,str(ROOT))
from source.pmx_prototype.ffmpeg_path import find_ffmpeg

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def log(msg):
    line=f"- {datetime.datetime.now():%Y-%m-%d %H:%M}　{msg}"
    print(line,flush=True)
    with DOC.open('a',encoding='utf8') as f:f.write('\n'+line+'\n')

def call(tag,entry,*args):
    with (RUNS/(tag+'.log')).open('xb') as f:
        proc=subprocess.Popen([sys.executable,'-u',str(BASE/entry),*map(str,args)],cwd=ROOT,stdout=f,stderr=f)
        print(entry,proc.pid,flush=True)
        code=proc.wait()
    if code:raise RuntimeError(f'{tag} exited {code}')
    print('Exited',proc.pid,flush=True)

def record(tag,m):
    dest=ROOT/'media/recordings'/('Anon_H1_'+tag+'.mp4')
    attempt=0
    job=tag+'_render'
    while (RUNS/(job+'.log')).exists() or dest.exists():
        attempt+=1
        job=tag+f'_render{attempt}'
        dest=ROOT/'media/recordings'/('Anon_H1_'+tag+f'_v{attempt+1}.mp4')
    call(job,'record_720p.py','--run',RUNS/tag,'--out',dest)
    verify_video(tag,m,dest)


def verify_video(tag,m,dest):
    import re
    # Decode every frame, preserve source timing and inspect source metadata.
    run=subprocess.run([find_ffmpeg(),'-hide_banner','-xerror','-i',str(dest),'-map','0:v:0',
        '-fps_mode','passthrough','-progress','pipe:1','-f','null','-'],capture_output=True,check=True)
    stream=run.stderr.decode(errors='replace').split('Stream mapping:')[0]
    if not re.search(r'Video:.*1280x720.*\b30 fps',stream):
        raise ValueError(stream)
    frames=int(re.findall(rb'(?m)^frame=(\d+)',run.stdout)[-1])
    if frames!=m['steps']:raise ValueError(f'Video length {frames}')
    (RUNS/tag/'video.json').write_text(json.dumps(dict(frames=frames,video=str(dest),fps=30)))
    log(f"{m['label']} [720P 实测](../../media/recordings/{dest.name}) 完整解码 {frames} 帧。")

def check(tag):
    ev=tag+'_eval'
    if not (RUNS/ev).exists():
        call(ev,'support_eval.py','--train',tag,'--run',ev,'--limit','12')
    if not (RUNS/ev/'library/library.json').exists():raise RuntimeError('Incomplete evaluation')
    m=next(iter(read(RUNS/ev/'result.json')['metrics'].values()))
    verdict='通过' if m['passed'] else '未通过 '+','.join(m['fail'])
    lengths=[e.get('consecutive_clear',0) for e in m['events']]
    log(f"{m['label']} [独立实测](../../output/mimicnow_h1/{ev}/result.json) {verdict}。完成 {m['steps']}/{m['planned']} 帧，连续净空 {lengths} 帧，水平平均误差 {m['xy_m']*100:.2f} cm。")
    if not (RUNS/ev/'video.json').exists():record(ev,m)
    return m

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--first',type=int,default=1,choices=range(1,9))
    p.add_argument('--last',type=int,default=8,choices=range(1,9))
    p.add_argument('--prefix',required=True)
    p.add_argument('--existing')
    p.add_argument('--prior',type=Path)
    p.add_argument('--landing',action='store_true')
    p.add_argument('--refine',action='store_true')
    args=p.parse_args()
    if not args.prefix.isidentifier() or (args.existing and not args.existing.isidentifier()):p.error('Invalid directory name')
    prior=args.prior
    for i in range(args.first,args.last+1):
        key='M'+str(i)
        tag=args.existing if i==args.first and args.existing else args.prefix+'_'+key
        if tag!=args.existing:
            log(f'{key} 启动，[训练看板](../../output/mimicnow_h1/{tag}/dashboard.html)。')
            extra=['--init',prior] if prior else []
            if args.landing:extra.append('--landing')
            if args.refine and i==args.first:extra.append('--refine')
            call(tag,'support_train.py','--run',tag,'--clip',key,'--epochs',18,*extra)
        events=(RUNS/tag/'events.jsonl').read_text().splitlines()
        if json.loads(events[-1])['status']!='待验收':raise RuntimeError('Training incomplete')
        if read(RUNS/tag/'settings.json')['clip']!=key:raise RuntimeError('Wrong motion')
        m=check(tag)
        if not m['passed']:
            log(f'{key} 暂停后续关卡，需按实测失败原因修正并复验。')
            return 2
        prior=RUNS/(tag+'_eval')/(key+'_support.pt')
    return 0

if __name__=='__main__':
    try:sys.exit(main())
    except Exception as exc:
        log(f'流水线异常 {exc}，后续关卡暂停。')
        raise
