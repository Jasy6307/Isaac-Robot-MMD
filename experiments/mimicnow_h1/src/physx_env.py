"""Small-batch H1 sampler. Import only after Isaac Lab AppLauncher."""
from hashlib import sha256
import torch
import yaml
import omni.usd
import omni.physics.tensors as tensors
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab_physx.physics.physx_manager_cfg import PhysxCfg

from .robot import load, index_maps
from .spec import BASE, convert, pack, split


class H1PhysX:
    def __init__(self, count):
        cfg = yaml.safe_load((BASE/"configs/h1.yaml").read_text(encoding="utf8"))
        self.data = load()
        asset = BASE / cfg["asset"]
        root = BASE.parents[1]
        if asset.resolve() != (root/self.data["asset"]).resolve():
            raise ValueError("Mismatched rig and USD")
        for name, digest in self.data["sha256"].items():
            if sha256((root/name).read_bytes()).hexdigest() != digest:
                raise ValueError("Re-audit changed input: "+name)
        self.dt = 1/cfg["physics_hz"]
        self.substeps = cfg["decimation"]
        if cfg["control_hz"]*self.substeps != cfg["physics_hz"] or cfg["backend"]!="physx":
            raise ValueError("Invalid clock/backend")
        self.device = "cuda:0"
        self.count = count
        self.sim = SimulationContext(SimulationCfg(
            device=self.device, dt=self.dt, render_interval=self.substeps,
            physics_prim_path="/World/Physics", use_fabric=True,
            physics=PhysxCfg(gpu_max_rigid_contact_count=65536, gpu_max_rigid_patch_count=16384)))
        stage = self.sim.stage
        UsdGeom.SetStageUpAxis(stage,"Z")
        UsdGeom.SetStageMetersPerUnit(stage,1.)
        self.sim.set_setting("/physics/disableContactProcessing",False)
        floor = UsdGeom.Cube.Define(stage,"/World/Ground")
        floor.CreateSizeAttr(1.)
        floor.AddTranslateOp().Set(Gf.Vec3d(0,0,-.05))
        floor.AddScaleOp().Set(Gf.Vec3f(1000,1000,.1))
        UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
        origins = {}
        groups = []
        for i in range(count):
            path = f"/World/envs/env_{i}"
            origin = (4.*(i%8),4.*(i//8),0.)
            UsdGeom.Xform.Define(stage,path).AddTranslateOp().Set(Gf.Vec3d(*origin))
            prim = stage.DefinePrim(path+"/Robot")
            prim.GetReferences().AddReference(asset.as_posix())
            # PhysX otherwise chooses waist_pitch as the articulation tree center.
            pelvis = stage.GetPrimAtPath(path+"/Robot/Bodies/pelvis")
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            prim.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
            UsdPhysics.ArticulationRootAPI.Apply(pelvis)
            PhysxSchema.PhysxArticulationAPI.Apply(pelvis)
            for a in prim.GetAuthoredAttributes():
                if a.GetName().startswith("physxArticulation:"):
                    pelvis.GetAttribute(a.GetName()).Set(a.Get())
            origins[str(prim.GetPath())] = origin
            for name in ("Visual","LivePose"):
                prim.GetChild(name).SetActive(False)
            for side in ("left","right"):
                foot = stage.GetPrimAtPath(path+f"/Robot/Bodies/{side}_ankle_roll")
                PhysxSchema.PhysxContactReportAPI.Apply(foot).CreateThresholdAttr(0.)
            group = UsdPhysics.CollisionGroup.Define(stage,f"/World/groups/g_{i}")
            group.GetCollidersCollectionAPI().CreateIncludesRel().AddTarget(prim.GetPath())
            groups.append(group)
        for group in groups:
            group.CreateFilteredGroupsRel().SetTargets([g.GetPath() for g in groups if g!=group])
        self.sim.reset()
        self.gpu = PhysxSchema.PhysxSceneAPI.Get(stage,"/World/Physics").GetEnableGPUDynamicsAttr().Get()
        self.view = tensors.create_simulation_view("torch",omni.usd.get_context().get_stage_id(),backend="physx")
        robot = self.robot = self.view.create_articulation_view("/World/envs/env_*/Robot/Bodies/pelvis")
        if robot.count!=count or robot.shared_metatype.fixed_base or not self.gpu or not robot.get_dof_positions().is_cuda:
            raise RuntimeError("Expected floating GPU articulations")
        self.names = list(robot.shared_metatype.dof_names)
        self.links = list(robot.shared_metatype.link_names)
        if self.links[0]!="pelvis" or set(self.links)!=set(self.data["bodies"]):
            raise RuntimeError("H1 requires the pelvis as the floating root and all 35 links")
        self.read_order,self.write_order = index_maps(self.data,self.names)
        paths = [str(p).removesuffix("/Bodies/pelvis") for p in robot.prim_paths]
        self.origins = torch.tensor([origins[p] for p in paths],device=self.device)
        self.ids = torch.arange(count,dtype=torch.int32,device=self.device)
        self.contact = self.view.create_rigid_contact_view(
            "/World/envs/env_*/Robot/Bodies/*_ankle_roll",["/World/Ground"],max_contact_data_count=2048)
        sensors = list(map(str,self.contact.sensor_paths))
        self.feet = torch.tensor([[sensors.index(f"{p}/Bodies/{s}_ankle_roll") for s in ("left","right")]
                                  for p in paths],device=self.device)
        self.cross = self.view.create_rigid_contact_view(
            "/World/envs/env_*/Robot/Bodies/left_ankle_roll",
            ["/World/envs/env_*/Robot/Bodies/right_ankle_roll"],max_contact_data_count=2048)
        self.cross_order = [list(map(str,self.cross.sensor_paths)).index(f"{p}/Bodies/left_ankle_roll")
                            for p in paths]
        self.limits = torch.tensor([j["limits"] for j in self.data["joints"]],device=self.device)
        self.scale = torch.tensor([j["effort"]/j["kp"] for j in self.data["joints"]],device=self.device)
        self.kd_ratio = torch.tensor([j["kd"]/j["effort"] for j in self.data["joints"]],device=self.device)
        self.xi = torch.zeros(count,35,device=self.device)
        self.xi[:,0] = self.data["material"]["dynamicFriction"]
        self.done = torch.zeros(count,dtype=torch.bool,device=self.device)
        self.initial = torch.zeros(count,75,device=self.device)
        self.initial[:,:3] = torch.tensor(self.data["bodies"]["pelvis"]["rest"],device=self.device)
        self.initial[:,3] = 1.
        self.previous = torch.zeros(count,31,device=self.device)
        self.frame = torch.zeros(count,dtype=torch.long,device=self.device)
        self.episode = self.frame.clone()
        self.reset()

    def state(self):
        pose = self.robot.get_root_transforms()
        # Pelvis COM is exactly at its link origin on this audited rig.
        vel = self.robot.get_root_velocities()
        return pack("state", p=convert(pose[:,:3]-self.origins),
                    wxyz=convert(pose[:,3:],"quaternion"),v=convert(vel[:,:3]),
                    omega=convert(vel[:,3:]),q=self.robot.get_dof_positions()[:,self.read_order],
                    qd=self.robot.get_dof_velocities()[:,self.read_order])

    def reset(self, ids=None, states=None):
        """states is a compact batch in ids order. All PhysX writes use full buffers."""
        ids = self.ids if ids is None else ids.to(device=self.device,dtype=torch.int32)
        rows = ids.long()
        s = self.initial[rows] if states is None else states
        if s.shape!=(len(ids),75) or not torch.isfinite(s).all():
            raise ValueError("Invalid reset state")
        x = split("state",s)
        if not ((x["wxyz"].norm(dim=-1)-1).abs()<1e-4).all():
            raise ValueError("Invalid reset rotation")
        robot = self.robot
        pose = robot.get_root_transforms().clone()
        pose[rows,:3] = convert(x["p"],inverse=True)+self.origins[rows]
        pose[rows,3:] = convert(x["wxyz"],"quaternion",True)
        vel = robot.get_root_velocities().clone()
        vel[rows] = torch.cat([convert(x[k],inverse=True) for k in ("v","omega")],-1)
        q,qd = robot.get_dof_positions().clone(),robot.get_dof_velocities().clone()
        q[rows],qd[rows] = x["q"][:,self.write_order],x["qd"][:,self.write_order]
        robot.set_root_transforms(pose,ids)
        robot.set_root_velocities(vel,ids)
        robot.set_dof_positions(q,ids)
        robot.set_dof_velocities(qd,ids)
        robot.set_dof_position_targets(q,ids)
        self.frame[rows] = 0
        self.previous[rows] = 0
        self.done[rows] = False
        self.episode[rows] += 1

    @torch.no_grad()
    def step(self, action, *, end_frame=None, time_limit=None, min_height=.45):
        """Capture transitions without auto-reset. Caller resets completed rows."""
        if self.done.any():
            raise RuntimeError("Reset completed rows before stepping")
        if action.shape!=self.previous.shape or action.device!=self.previous.device or action.dtype!=self.previous.dtype or not torch.isfinite(action).all():
            raise ValueError("Invalid action")
        state = self.state()
        target = (action*self.scale).clamp(self.limits[:,0],self.limits[:,1])
        self.robot.set_dof_position_targets(target[:,self.write_order].contiguous(),self.ids)
        contacts, cross, demand = [], [], []
        for _ in range(self.substeps):
            # Pre-solve PD demand / effort. Implicit solver torques can differ.
            q = self.robot.get_dof_positions()[:,self.read_order]
            qd = self.robot.get_dof_velocities()[:,self.read_order]
            demand.append((target-q)/self.scale-self.kd_ratio*qd)
            self.sim.step(render=False)
            forces = self.contact.get_contact_force_matrix(self.dt)
            contacts.append(convert(forces[self.feet,0,:]))
            cross.append(convert(self.cross.get_contact_force_matrix(self.dt)[self.cross_order].sum(1)))
        nxt = self.state()
        term = (nxt[:,2]<min_height) | ~torch.isfinite(nxt).all(-1)
        clip_end = self.frame+1>=end_frame if end_frame is not None else torch.zeros_like(term)
        timeout = self.frame+1>=time_limit if time_limit is not None else torch.zeros_like(term)
        self.done.copy_(term|clip_end|timeout)
        out = dict(s=state,s1=nxt,a=action.clone(),a_prev=self.previous.clone(),target=target,
                   contact=torch.stack(contacts,1),foot_pair=torch.stack(cross,1),
                   episode=self.episode.clone(),f=self.frame.clone(),
                   xi=self.xi.clone(),clipped=target!=action*self.scale,pd_ratio=torch.stack(demand,1),
                   term=term,clip_end=clip_end,timeout=timeout,done=self.done.clone())
        self.previous.copy_(action)
        self.frame += 1
        return out
