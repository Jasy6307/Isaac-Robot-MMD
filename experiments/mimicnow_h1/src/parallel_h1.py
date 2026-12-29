"""Replicated H1 GPU scene for D2. Import only after Isaac Lab AppLauncher."""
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


from .physx_env import H1PhysX
import omni.kit.app
omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate('isaacsim.core.cloner',True)
from isaacsim.core.cloner import Cloner
import numpy as np


class ParallelH1(H1PhysX):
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
            physics=PhysxCfg(gpu_max_rigid_contact_count=max(65536,count*64), gpu_max_rigid_patch_count=max(16384,count*32))))
        stage = self.sim.stage
        UsdGeom.SetStageUpAxis(stage,"Z")
        UsdGeom.SetStageMetersPerUnit(stage,1.)
        self.sim.set_setting("/physics/disableContactProcessing",False)
        floor = UsdGeom.Cube.Define(stage,"/World/Ground")
        floor.CreateSizeAttr(1.)
        floor.AddTranslateOp().Set(Gf.Vec3d(0,0,-.05))
        floor.AddScaleOp().Set(Gf.Vec3f(1000,1000,.1))
        UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
        self.cloner = Cloner(stage=stage)
        self.cloner.define_base_env('/World/envs')
        envs = self.cloner.generate_paths('/World/envs/env',count)
        side_len = int(np.ceil(np.sqrt(count)))
        ids = np.arange(count)
        positions = np.stack([ids%side_len,ids//side_len,ids*0],1)*2.0
        origins = {path+'/Robot':pos.tolist() for path,pos in zip(envs,positions)}
        UsdGeom.Xform.Define(stage,envs[0])
        path = envs[0]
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
        for name in ("Visual","LivePose"):
            prim.GetChild(name).SetActive(False)
        for side in ("left","right"):
            foot = stage.GetPrimAtPath(path+f"/Robot/Bodies/{side}_ankle_roll")
            PhysxSchema.PhysxContactReportAPI.Apply(foot).CreateThresholdAttr(0.)
        self.cloner.clone(source_prim_path=path,prim_paths=envs,positions=positions,
                          replicate_physics=True,enable_env_ids=True,clone_in_fabric=False)
        print("REPLICATED",count,flush=True)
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
            "/World/envs/env_*/Robot/Bodies/*_ankle_roll",["/World/Ground"],max_contact_data_count=max(2048,count*16))
        sensors = {str(name):idx for idx,name in enumerate(self.contact.sensor_paths)}
        if len(sensors)!=count*2 or len(set(paths))!=count:
            raise RuntimeError("Missing feet or duplicate environment paths")
        self.feet = torch.tensor([[sensors[f"{p}/Bodies/{s}_ankle_roll"] for s in ("left","right")]
                                  for p in paths],device=self.device)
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

    @torch.no_grad()
    def advance(self, state, target, end_frame):
        target = target.clamp(self.limits[:,0],self.limits[:,1])
        self.robot.set_dof_position_targets(target[:,self.write_order].contiguous(),self.ids)
        forces = []
        for _ in range(self.substeps):
            self.sim.step(render=False)
            f = self.contact.get_contact_force_matrix(self.dt)
            forces.append(f[self.feet,0,2])
        nxt = self.state()
        term = (nxt[:,2]<.70) | ~torch.isfinite(nxt).all(-1)
        self.frame.add_(1)
        self.done.copy_(term | (self.frame>=end_frame))
        return dict(s=state,target=target,s1=nxt,contact=torch.stack(forces,1),
                    episode=self.episode.clone(),term=term,done=self.done.clone())

    def step(self,*args,**kwargs):
        raise RuntimeError("Use advance for D2 training or H1PhysX for full contact diagnostics")
