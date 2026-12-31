"""Export both the measured first replica and its reference using the shared Anon WebGL viewer."""
from reference_viewer.export import HERE,QA,HISTORY,read,sha,dump,pack,check,avatar,ASSET,RIG,Rotation,b64decode
from pool46 import W,ROOT,digest,save,np
import shutil,json
from collections import Counter
from movie444 import archives as checked
OUT=ROOT.parents[1]/'media/recordings/Anon_H1_U46'
L=W/'library'
labels=dict(C1='C1 训练',train='新增训练',validation='验证',blind='盲测')
def main():
    OUT.mkdir(exist_ok=True)
    (OUT/'clips').mkdir(exist_ok=True)
    db=read(L/'manifest.json')
    ids=list(db)
    assert len(ids)==1200
    archives={};where={}
    for run in [ROOT/'U453/prior',W/'zero']:
        _,plan,s,_,_=checked(run)
        assert s['model']==read(L/'seal.json')['model']
        archives[run]=s
        for key,v in plan.items():
            k=key.split('_')[1]
            if k in db:
                assert k not in where and v['ref_hash']==db[k]['ref_hash']
                where[k]=run,key
    assert where.keys()==db.keys()
    with np.load(L/db[ids[0]]['path']) as a:names=a['names'].tolist()
    mesh=avatar(names)
    model=read(HERE.parent/'configs/anon_v4.json')
    box=model['bodies']['left_ankle_roll']['colliders'][0]
    half=box['dims_usd'][0]/2
    corners=np.array([[v,-box['points_h1'][tip][0],box['points_h1'][tip][2]]
                      for tip in ('heel','toe') for v in (-half,half)])
    feet=[names.index(side+'_ankle_roll') for side in ('left','right')]
    items=[]
    max_err=0
    for k in ids:
        p=L/db[k]['path']
        m=db[k]
        q=m['qa']
        check(not q['warnings'] and sha(p)==m['ref_hash'], k)
        t=m['native_steps']
        end=t+q['tail_steps']
        with np.load(p,allow_pickle=False) as a:
            poses=a['poses']
            contact=a['contact']
            sole=a['sole']
            dyn=a['id_ok']
            depth=a['collision_mm']
            check(names==a['names'].tolist() and len(names)==35 and poses.shape==(end+61,35,7)
                  and np.isfinite(poses).all() and np.allclose(np.linalg.norm(poses[:,:,3:],axis=2),1,atol=1e-5)
                  and np.allclose(poses[:,:,0:3],a['bones'][:,:,[1,0,2]]*[1,-1,1],atol=1e-5),k+' poses')
        angles=Rotation.from_quat(poses[:,feet,3:].reshape(-1,4)).as_matrix().reshape(-1,2,3,3)
        foot=poses[:,feet,None,:3]+corners@angles.transpose(0,1,3,2)
        err=float(np.abs(foot[:end+1]-sole[...,[1,0,2]]*[1,-1,1]).max())
        max_err=max(err,max_err)
        z=foot[...,2].min(2)
        check(err<1e-5 and np.array_equal(z<=.002,contact),k+' contact '+str(err))
        check(len(dyn)==end-1 and abs(float(dyn.mean())-q['id_feasible'])<1.e-7
              and len(depth)==end+1 and abs(float(depth.max())-q['max_depth_mm'])<1.e-6,k+' QA')
        values=dict(poses=pack(poses), soles=pack(np.concatenate((foot.mean(2)[...,:2],z[...,None]),axis=2)),
                    contact=pack(contact,'u1'), dyn=pack(dyn,'u1'), depth=pack(depth))
        run,key=where[k]
        row=archives[run]['items'][key]
        measured=run/(key+'.npz')
        assert digest(measured)==row['movie']['sha256'] and row['ref_hash']==m['ref_hash']
        with np.load(measured,allow_pickle=False) as f:
            actual=f['poses'][:,[f['names'].tolist().index(n) for n in names]].astype(float)
        assert len(actual)==row['durations'][0]==row['movie']['steps'] and np.isfinite(actual).all()
        ar=Rotation.from_quat(actual[:,feet,3:].reshape(-1,4)).as_matrix().reshape(-1,2,3,3)
        af=actual[:,feet,None,:3]+corners@ar.transpose(0,1,3,2)
        values['measured']=pack(actual)
        values['measuredSoles']=pack(np.concatenate((af.mean(2)[...,:2],af[...,2].min(2)[...,None]),axis=2))
        values['measuredContact']=pack(af[...,2].min(2)<=.002,'u1')
        script='loadReference('+dump(k)+','+dump(values)+');'
        path=OUT/'clips'/(k+'.js')
        path.write_text(script,encoding='utf8')
        # Exact disk round-trip at the precision used in WebGL.
        recovered=json.loads(path.read_text(encoding='utf8').split(',',1)[1][:-2])
        for field,x,dtype in [('measured',actual,'<f4'),('poses',poses,'<f4'),('contact',contact,'u1'),('dyn',dyn,'u1'),('depth',depth,'<f4')]:
            check(np.array_equal(np.frombuffer(b64decode(recovered[field]),dtype),x.astype(dtype).ravel()),k+field)
        src=m['original']
        items.append(dict(id=k,title=m['name'],source=m['source'],dataset=src['dataset'],
                          tag=HISTORY.get(k,m['category']),historic=m['split']=='C1',split=m['split'],fold=labels[m['split']],passed=int(sum(row['outcomes'])),measured=len(actual),verdict=' / '.join(row['movie']['fail']) or '通过',desc=src['description'],
                          fps=src['raw_fps'],first=m['first'],last=m['last'],native=t,end=end,
                          sha=m['ref_hash'],quality={j:q[j] for j in QA}))

    for item in items:
        item['verdict']=item['verdict'].replace('termination','提前终止').replace('tracking','跟踪超差').replace('finish','末段未过')
    (OUT/'catalog.js').write_text('const library='+dump(items)+';',encoding='utf8')
    (OUT/'avatar.js').write_text('const avatar='+dump(mesh)+';',encoding='utf8')
    for f in ['scene.js','style.css']:shutil.copyfile(HERE/f,OUT/f)
    html=(HERE/'index.html').read_text(encoding='utf8')
    html=html.replace('训练动作库','动作库 · U4.6').replace('训练清单','动作清单').replace('327 条动作来自训练白名单。','1,200 条来自训练与测试清单。').replace('没有策略控制、真实受力或布料物理。','切换至 C1 可看第一位置的实测姿态，提前终止时定格。接触、动力学与碰撞指标始终显示参考。').replace('87 条既有动作按动作名称补充分组，240 条沿用库中主类。','新动作按主运动特征分类。')
    html=html.replace('<option value="old">既有 87</option><option value="new">新增 240</option>',''.join(f'<option value="{k}">{v} {sum(t["split"]==k for t in items)}</option>' for k,v in labels.items()))
    html=html.replace('<div class="badge">仅参考动作　·　无策略</div>','<a href="dashboard.html" style="color:inherit">总览</a><button id="actual">切换至 C1</button>')
    html=html.replace('</header>','</header><div id="runlabel" style="position:fixed;bottom:0;left:50%;transform:translateX(-50%);z-index:6;background:#121d37;color:white;border-radius:6px;padding:2px 10px;font-size:12px;pointer-events:none;white-space:nowrap"></div>')
    player=(HERE/'player.js').read_text(encoding='utf8')
    player=player.replace("(batch==='old')===m.historic","batch===m.split").replace("(item.historic?'既有':'新增')","item.fold").replace("text('desc',item.desc)","text('desc','C1 '+item.passed+'/16 · 首位置 '+item.verdict+' · '+item.desc)")
    player=player.replace('data={poses:unpack(blob.poses)', 'data={actual:unpack(blob.measured),actualFeet:unpack(blob.measuredSoles),poses:unpack(blob.poses)').replace('if(data.poses.length!==','if(data.actual.length!==245*m.measured||data.actualFeet.length!==6*m.measured||data.poses.length!==')
    player=player.replace('function paint(){if(render&&data) render(data,index,cam)}',"""let measuredMode=false
$('actual').onclick=()=>{measuredMode=!measuredMode;$('actual').textContent=measuredMode?'切换至参考':'切换至 C1';if(data)display(index)}
function paint(){
  if(!render||!data)return
  const i=Math.min(item.measured-1,Math.max(0,index-1))
  render(measuredMode?{...data,poses:data.actual,soles:data.actualFeet}:data,measuredMode?i:index,cam)
  $('runlabel').textContent=measuredMode?'C1 · 首位置 '+item.verdict+' · '+item.passed+'/16'+(index>item.measured?' · 已定格':'')+' · 指标为参考':'参考 · '+item.fold+' · C1 '+item.passed+'/16'
}""")
    player=player.replace('actual:unpack(blob.measured),','actual:unpack(blob.measured),actualTouch:unpack(blob.measuredContact,Uint8Array),').replace('soles:data.actualFeet}', 'soles:data.actualFeet,contact:data.actualTouch}')
    assert 'let measuredMode' in player and 'batch===m.split' in player and 'contact:data.actualTouch' in player
    html=html.replace('U4.4.3','U4.6').replace('浏览训练参考','对照参考与实测').replace('显示参考几何高度','随画面显示几何高度').replace('当前帧逆动力学','参考帧逆动力学').replace('当前帧自碰深度','参考帧自碰深度').replace('接触、动力学与碰撞指标始终显示参考。','足高随画面切换。下方时间轴、动力学与碰撞指标始终显示参考。').replace('物理质检','参考质检')
    player=player.replace('data.contact[index*2+k]', '(measuredMode?data.actualTouch[2*Math.min(item.measured-1,Math.max(0,index-1))+k]:data.contact[index*2+k])').replace('data.soles[index*6+k*3+2]', '(measuredMode?data.actualFeet[6*Math.min(item.measured-1,Math.max(0,index-1))+k*3+2]:data.soles[index*6+k*3+2])').replace('指标为参考','时间轴和质检为参考')
    (OUT/'index.html').write_text(html,encoding='utf8')
    (OUT/'player.js').write_text(player,encoding='utf8')
    save(OUT/'verification.json',dict(clips=len(items),frames=sum(x['end']+61 for x in items),actual=sum(x['measured'] for x in items),corner_error_m=max_err,hash=digest(L/'seal.json')))
    print(read(OUT/'verification.json'))
if __name__=='__main__':main()
