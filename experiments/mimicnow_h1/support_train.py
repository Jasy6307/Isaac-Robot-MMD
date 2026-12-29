"""GPU population search for feedback gains alongside D2.0 model and residual updates."""
from pathlib import Path
import os,time,traceback,json,argparse,random,copy,html
from src.d20_monitor import Meter,write
BASE=Path(__file__).resolve().parent
RUNS=BASE.parents[1]/'output/mimicnow_h1'
p=argparse.ArgumentParser()
p.add_argument('--run',required=True)
p.add_argument('--clip',choices=['M'+str(i) for i in range(1,9)]+[f'G{i:02}' for i in range(1,13)],default='M1')
p.add_argument('--epochs',type=int,default=12)
p.add_argument('--seed',type=int,default=42)
p.add_argument('--init',type=Path)
p.add_argument('--landing',action='store_true')
p.add_argument('--refine',action='store_true')
args=p.parse_args()
if not args.run.isidentifier():p.error('new run name required')
out=RUNS/args.run
out.mkdir(exist_ok=False)
(out/'pid.txt').write_text(str(os.getpid()))
cfg=json.loads((BASE/'configs/d20.json').read_text())
write(out/'settings.json',json.dumps(dict(**vars(args),**cfg),default=str))
meter=Meter()
history=[]
def report(status,**info):
    data=dict(clock=time.strftime('%F %T'),status=status,clip=args.clip,**meter.report(),**info)
    history.append(data)
    with (out/'events.jsonl').open('a') as f:f.write(json.dumps(data)+'\n')
    print(json.dumps(data),flush=True)
    rows=''.join('<tr>'+''.join('<td>'+html.escape(str(row.get(k,'')))+'</td>' for k in ('clock','status','epoch','frame','alive','full','best','free_pct','gpu_pct','ml','al','vl'))+'</tr>' for row in reversed(history))
    write(out/'dashboard.html',f"""<!DOCTYPE html><meta charset=utf-8><meta http-equiv=refresh content=12>
    <title>H1 · {args.clip}</title><style>body{{font:16px system-ui;background:#101927;color:#d0dfef;padding:3%}}th,td{{padding:9px;border-bottom:1px solid #334456;text-align:right}}th,h1{{color:#83e7ce}}</style>
    <h1>爱音 H1 · {args.clip}　{html.escape(status)}</h1><p>{cfg['envs']:,} 并行　120 / 30 Hz　模型 {cfg['wm']}　策略 {cfg['actor']}　完整回合还需独立验收</p>
    <table><tr><th>时间</th><th>状态</th><th>代</th><th>帧</th><th>存活</th><th>跑完</th><th>最佳代价↓</th><th>最低余量%</th><th>GPU%</th><th>模型损失</th><th>策略代价</th><th>价值损失</th></tr>{rows}</table>""")

report('初始化')
from isaaclab.app import AppLauncher
app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app

def run():
    import torch
    from src.parallel_h1 import ParallelH1
    from src.d20_loop import Loop
    from src.support import action,CENTER,SIGMA,LANDING,LANDING_SIGMA
    from src.motion_library import MotionLibrary,geometry
    from src.spec import convert
    torch.set_num_threads(2)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('highest')
    n=cfg['envs']
    e=ParallelH1(n)
    library=RUNS/('U1_holdout_v1/library' if args.clip.startswith('G') else 'stage_d_m01/library')
    loop=Loop(e,RUNS,cfg['blocks'],[args.clip],library)
    lib=MotionLibrary(library)
    meta=lib.clips[args.clip]
    x,c=lib.get(args.clip)
    dev=e.device
    ref=torch.tensor(x,device=dev)
    feet=torch.tensor(c,device=dev)
    end=len(x)-1
    ankles=torch.tensor(geometry(x)[0],device=dev,dtype=torch.float32)
    links=[e.links.index(side+'_ankle_roll') for side in ('left','right')]
    required={t:ev['foot'] for ev in meta['events'] for t in range(ev['start']+1,ev['end']+1)}
    landing={t for ev in meta['events'] for t in range(ev['end']+3,ev['end']+7)}
    init=e.initial.clone()
    init[:,13:44]=ref[0,18:49]
    center=torch.tensor(CENTER,device=dev)
    sigma=torch.tensor(SIGMA,device=dev)
    if args.init:
        prev=torch.load(args.init,map_location=dev,weights_only=True)
        center=prev['params'][0]
        loop.actor.feedback.load_state_dict(prev['feedback'])
    scale=sigma*(.18 if args.init and prev['clip']==args.clip else .65 if args.init else 1.)
    if args.landing or len(center)>len(CENTER):
        if len(center)==len(CENTER):
            center=torch.cat((center,center.new_tensor(LANDING)))
        extra=sigma.new_tensor(LANDING_SIGMA)
        sigma=torch.cat((sigma,extra))
        scale=torch.cat((scale,extra))
    if args.refine:
        if not args.init or prev['clip']!=args.clip:raise ValueError('Refine only on the same reference')
        scale=.04*sigma
        scale[26:]=.15*sigma[26:]
    actor=copy.deepcopy(loop.actor).eval().requires_grad_(False)
    report('物理就绪')
    # Fill only complete 60-step blocks. Rows following a fall cannot win.
    for epoch in range(1,args.epochs+1):
        if not args.refine:
            actor.feedback.load_state_dict(loop.actor.feedback.state_dict())
        params=center+torch.randn(n,len(center),device=dev)*scale
        params[0]=center
        if args.landing:
            # Two independent world locations for each control law.
            params[n//2:]=params[:n//2]
        e.reset(states=init)
        alive=torch.ones(n,device=dev,dtype=torch.bool)
        cost=torch.zeros(n,device=dev)
        length=torch.zeros_like(cost)
        buf=None
        for t in range(1,end+1):
            with torch.no_grad():
                s=e.state()
                k=min(t+6,end)
                r=ref[t].expand(n,-1)
                a=action(actor,s,r,ref[k].expand(n,-1),params)
                tr=e.advance(s,(a/e.scale)*e.scale,end)
                z=tr['s1']
                if not torch.isfinite(z).all():raise ValueError('Nonfinite states')
                hit=tr['contact'].mean(1)>5
                err=(z[:,:3]-r[:,:3])
                loss=120*err.square().sum(1)+3*z[:,4:6].square().sum(1)+.14*z[:,7:10].square().sum(1)
                loss+=.8*(z[:,13:44]-r[:,18:49]).square().sum(1)+1.5*(hit!=feet[t]).float().sum(1)
                loss+=4*(~hit.any(1)).float()
                if t>end-60:loss+=500*err[:,:2].square().sum(1)+3*z[:,7:9].square().sum(1)
                cost+=torch.where(alive,loss.clamp_max(10),10.)
                if t in required:
                    cost+=15*(~hit[:,1-required[t]]).float()
                if t in landing or t==end or (t in required and t%6==0):
                    pos=convert(e.robot.get_link_transforms()[:,links,:3]-e.origins[:,None])
                    miss=(pos-ankles[t]).norm(dim=-1).amax(1)
                    cost+=(miss-.015).clamp(0,.15)*(400 if t in landing or t==end else 40)
                    if t in landing or t==end:cost+=30*(~hit.all(1)).float()
                if t>end-60:cost+=4*(~hit.all(1)).float()
                alive &= ~tr['term']
                length+=alive.float()
                j=(t-1)%60
                if t-j+59<=end:
                    if j==0:
                        ring=loop.replay
                        # No learner runs during collection. Recycle the oldest
                        # block before the next push, retaining two full blocks
                        # for each model and policy update.
                        if len(ring.blocks)==ring.capacity:
                            buf=ring.blocks[ring.next]
                            del buf[5],buf[20]
                        else:
                            buf={l:v.new_empty((60,*v.shape)) for l,v in tr.items()}
                            buf['index']=e.frame.new_empty((60,n))
                            buf['future']=torch.empty_like(buf['index'])
                    for l,v in tr.items():buf[l][j].copy_(v)
                    buf['index'][j].fill_(meta['offset']+t)
                    buf['future'][j].fill_(meta['offset']+k)
                reset=e.ids[tr['term']]
                if len(reset):e.reset(reset,init[reset.long()])
            if t%60==0:
                loop.replay.push(buf)
                buf=None
                for _ in range(n*4//cfg['wm']):
                    ml,_=loop.model_step(cfg['wm'])
                for _ in range(n//cfg['actor']):
                    al,vl,_=loop.policy_step(cfg['actor'])
                report('训练',epoch=epoch,frame=t,alive=int(alive.sum()),ml=round(float(ml),5),al=round(float(al),5),vl=round(float(vl),5))
                if meter.read()<.06*meter.total:raise MemoryError('Reserve below 6%')
        cost+=(end-length)*5+(~alive).float()*1000
        if args.landing:
            pair=cost.reshape(2,-1)
            cost=pair.mean(0)*.6+pair.max(0).values*.4
        top=cost.topk(128,largest=False).indices
        elite=params[top]
        center=elite.mean(0)
        scale=torch.maximum(.85*elite.std(0),sigma*(.005 if args.refine else .04))
        if args.refine:
            center=.5*center+.5*elite[0]
        torch.save(dict(params=elite.cpu(),cost=cost[top].cpu(),length=length[top].cpu(),
                        feedback=actor.feedback.state_dict(),clip=args.clip,epoch=epoch),out/f'elite_{epoch:03}.pt')
        torch.save(loop.checkpoint(),out/'latest.tmp')
        os.replace(out/'latest.tmp',out/'latest.pt')
        report('候选',epoch=epoch,frame=end,full=int(alive.sum()),best=round(float(cost.min()),4),longest=int(length.max()))
        if int(alive.sum())>=128 and epoch>=5 and float(cost.min())<40:break
    report('待验收')

code=1
try:
    run()
    code=0
except BaseException as exc:
    traceback.print_exc()
    report('异常 '+str(exc)[:160])
finally:
    meter.finish(out/'gpu.json')
    app.close(exit_code=code)
