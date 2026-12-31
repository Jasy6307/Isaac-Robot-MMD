"""Matched C1 origins on all 1200 motions, with independent CPU command replay."""
from bank466 import U,L,HERE,SEAL,verify,read,save,digest,np,c1
from unittest.mock import patch
from pathlib import Path
import sys,eval443
base=c1.protocol
B=U
from phase468 import U as PREV
from eval468 import plan as previous_plan,protocol as previous_protocol,candidate as previous_actor
U=B.parent/'U473'
ARMS=('base','feed','limit','both')
def plan(split):
    return read(U/'lock.json')['plan']
def protocol(folder):
    p=previous_protocol(PREV/'selected')
    assert p['model']=='5024ad18f1ea82547e206855d1ada9668b74753b7cdda718e9821f8c18087213'
    assert folder.name in ARMS
    p.update(controller='eval473.'+folder.name)
    return dict(p,variant=folder.name,qa=digest(U/'lock.json'),implementation=digest(Path(__file__)))
def candidate(folder,device='cpu'):
    import torch
    from src.robot import load
    model=previous_actor(PREV/'selected',device)
    original=model.command
    legs=model.index[3:]
    lo,hi=torch.tensor([j['limits'] for j in load()['joints']],device=device,dtype=torch.float32)[legs].T
    assert ((hi-lo)>.16).all()
    def control(self,a,prev,row):
        cmd,u=original(a,prev,row)
        y=cmd[:,legs]
        if folder.name in ('feed','both'):
            # qdot preview during final rising support only. Heights normalized by 25 mm.
            gate=(row[:,221:223].amin(1)<.4)&(row[:,248:250].amin(1)>.6)
            gain=gate*(row[:,14]/.8).clamp(0,1)
            y=y+gain[:,None]*(.020*row[:,49+legs]).clamp(-.08,.08)
        if folder.name in ('limit','both'):
            center=y.clamp(lo+.08,hi-.08)
            y=center+.08*torch.tanh((y-center)/.08)
        cmd[:,legs]=y
        return cmd,u
    # accept442b temporarily shadows and then deletes the instance command on each page.
    if folder.name!='base':
        model.__class__=type('ControlledPolicy',(type(model),),{'command':control})
    return model
def instrument(folder):
    import torch
    from src.u42 import FootSensors
    from src.spec import convert
    refs,_=c1.grid()
    pages=eval443.pages(plan(folder.name),refs)
    advance=FootSensors.advance
    page_index=-1
    frames=[]
    def measured(self,cmd):
        nonlocal page_index,frames
        e=self.e
        if not hasattr(self,'sample_page'):
            page_index+=1
            self.sample_page=pages[page_index]
            slots=list(self.sample_page)
            self.take=torch.tensor([j+i*eval443.WIDTH for i in range(16) for j in slots],device=e.device)
            self.count=max(len(eval443.reference(plan_cache[k]))-1 for k in self.sample_page.values())
            return advance(self,cmd)
        real=e.sim.step;robot=e.robot
        ids=self.take
        def read_substep(*a,**kw):
            v=real(*a,**kw)
            def grab(x):return x[ids][:,e.read_order].clone()
            tau=grab(robot.get_dof_projected_joint_forces())
            q=grab(robot.get_dof_positions())
            vel=grab(robot.get_dof_velocities())
            ground=convert(e.contact.get_contact_force_matrix(e.dt)[e.feet[ids],0,:]).reshape(len(ids),6)
            frames.append(torch.cat([tau,q,vel,ground,cmd[ids],grab(robot.get_dof_position_targets())],1))
            return v
        with patch.object(e.sim,'step',read_substep):result=advance(self,cmd)
        if len(frames)==self.count*4:
            arr=torch.stack(frames).cpu().numpy().reshape(self.count*4,16,-1,161)
            assert np.isfinite(arr).all()
            for j,k in enumerate(self.sample_page.values()):
                n=len(eval443.reference(plan_cache[k]))-1
                a=arr[:4*n,:,j]
                np.savez(folder/'sensor'/(k+'.npz'),tau=a[:,:,:31],q=a[:,:,31:62],qd=a[:,:,62:93],force=a[:,:,93:99].reshape(-1,16,2,3),cmd=a[:,:,99:130],target=a[:,:,130:])
            print('SUBSTEPS',page_index,arr.shape,np.abs(arr[:,:,:,:31]).max(),flush=True)
            frames=[]
        return result
    plan_cache=plan(folder.name)
    (folder/'sensor').mkdir(parents=True)
    return patch.object(FootSensors,'advance',measured)

def audit(folder):
    import torch
    from src.u444 import obs
    from src.kinematics import Kinematics
    from src.robot import load
    from audit444 import inspect_clip,replay
    torch.set_num_threads(2)
    out=folder/'eval'
    spec=protocol(folder)
    s=read(out/'summary.json')
    p=plan(None)
    assert all(s[k]==v for k,v in spec.items())
    assert read(out/'plan.json')==p and digest(out/'plan.json')==s['plan']
    assert list(p)==list(s['items']) and eval443.groups(s['items'])==s['groups']
    actor=candidate(folder)
    refs,origins=c1.grid()
    fk=Kinematics(load())
    result={}
    history=read(B/'history.json')
    with torch.inference_mode():
        for i,page in enumerate(eval443.pages(p,refs)):
            records={}
            for slot,k in page.items():
                v=s['items'][k]
                assert (k not in history or v['planned']==history[k]['planned']) and v['group']==p[k]['group']
                assert len(v['outcomes'])==16 and sum(v['outcomes'])==16*v['pass_rate']
                result[k],records[k]=inspect_clip(out,k,p[k],v,i,slot,origins,fk)
            for k,e in replay(actor,records,obs).items():
                assert e<1e-5
                result[k]['cmd_error']=e
    assert result.keys()==p.keys()
    save(out/'audit.json',dict(verified=True,items=result,model=s['model'],summary=digest(out/'summary.json'),plan=s['plan'],repetitions=16))
    print(folder.name,{g:v['majority'] for g,v in s['groups'].items()},max(v['cmd_error'] for v in result.values()))
if __name__=='__main__':
    assert __debug__ and sys.argv[1].isidentifier()
    folder=U/'final'/sys.argv[1]
    if '--audit' in sys.argv:audit(folder)
    else:
        with patch.object(c1,'protocol',lambda:protocol(folder)),patch.object(c1,'actor',lambda d:candidate(folder,d)),patch.object(c1,'selection',plan):
            if '--check' in sys.argv:
                import torch
                torch.set_num_threads(2)
                c1.execute(None,plan(None))
            else:
                with instrument(folder):c1.evaluate(folder,'eval')
