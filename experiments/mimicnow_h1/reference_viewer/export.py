"""Build a local, reference-only Anon player. No simulator, policy or training imports."""
from pathlib import Path
from collections import Counter
from base64 import b64encode, b64decode
import hashlib
import json
import shutil
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
U = ROOT / 'output/mimicnow_h1/U443'
LIB = U / 'library'
OUT = ROOT / 'media/recordings/Anon_H1_Training327'
RIG = ROOT / 'output/anon_physical_v4_plagenhoef_female_v1/manifest.json'
ASSET = ROOT / 'output/pmx_prototype/character.usdc'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def pack(x, dtype='<f4'):
    return b64encode(np.ascontiguousarray(x, dtype=dtype).tobytes()).decode('ascii')


def check(cond, label):
    if not cond:
        raise ValueError(label)


def avatar(names):
    rig = read(RIG)
    check(Path(rig['source']).resolve() == ASSET.resolve(), 'different visual source')
    stage = Usd.Stage.Open(str(ASSET))
    body = stage.GetPrimAtPath('/Character/Body')
    def data(key):
        return np.array(body.GetAttribute(key).Get())
    skel, = [p for p in stage.Traverse() if p.GetTypeName() == 'Skeleton']
    bind = np.asarray(skel.GetAttribute('bindTransforms').Get())
    check(np.allclose(bind[:, :3, :3], np.eye(3)) and
          np.allclose(bind[:, 3, :3], rig['rest_positions']) and
          np.allclose(data('primvars:skel:geomBindTransform'), np.eye(4)), 'rig bind mismatch')
    owners = np.array([names.index(i) for i in rig['bone_owners']])
    vertices = data('points')
    links = owners[data('primvars:skel:jointIndices').reshape(-1,4)]
    weights = data('primvars:skel:jointWeights').reshape(-1,4)
    check(np.allclose(weights.sum(1), 1) and np.all(data('faceVertexCounts') == 3), 'skin data')
    # A bone stays rigid relative to its owning link. Inverse bind cancels the
    # bind point, leaving R_link * (vertex - link_origin) + link_position.
    origins = np.array([rig['links'][n]['origin'] for n in names])
    attrs = np.column_stack((vertices, data('normals'), data('primvars:st'), links, weights))
    faces = data('faceVertexIndices').reshape(-1,3)
    textures, groups, cover = {}, [], []
    for child in body.GetChildren():
        indices = np.asarray(child.GetAttribute('indices').Get())
        cover.extend(indices.tolist())
        material, = child.GetRelationship('material:binding').GetTargets()
        file = stage.GetAttributeAtPath(str(material)+'/Texture.inputs:file').Get()
        tex = Path(file.resolvedPath)
        if tex.name not in textures:
            textures[tex.name] = 'data:image/png;base64,'+b64encode(tex.read_bytes()).decode('ascii')
        groups.append([tex.name, pack(faces[indices], '<u2')])
    check(sorted(cover)==list(range(len(faces))) and faces.max()<65536, 'triangle partition')
    return dict(mesh=pack(attrs),origins=pack(origins),textures=textures,groups=groups,
                names=names, vertexCount=len(attrs),triangles=len(faces))


# Descriptive filters for the 87 previously unclassified historical recordings.
# New clips retain the catalog's assigned primary category.
TAGS = {
    '高速移动':'A08 B01',
    '降速换步':'D05 E05 A01 A04 A17 A18 A19 B03',
    '转向':'C08 C13 C15 E03 A05 A06 A10 A20 A24 R01',
    '后退侧移':'C12 S11 S12 S13 S14 N05 N06 P04 P05 A07 A12 A21 A23 B02 B07 B08 R08 R09 R11 R12',
    '行进摆臂':'C14 S07 S08 R05 R07',
    '持续单脚支撑':'C10 D01',
    '原地手势与屈伸':'C01 C02 C03 C04 C05 C06 C07 C09 C11 S01 S02 S03 S04 S05 D02 D03 N01 N02 N03 P01 P02 R02 R03 R04',
    '步幅节奏与换重':'S06 S09 S10 S15 D04 D06 N04 E01 E02 E04 E06 P03 P06 B04 R06 R10'
}
HISTORY = {k:tag for tag,keys in TAGS.items() for k in keys.split()}
QA = ('slip_mps','sole_rms_cm','id_feasible','max_depth_mm','root_shift_cm',
      'wrist_rms_cm','velocity_fraction','native_id','native_slip_mps','tail_id',
      'tilt_deg','twist_deg','end_mps','false_air','pair_count','near_p95_mps')


def build():
    seal = read(LIB/'seal.json')
    check(seal['schema']=='u443.1','unexpected version')
    for f,h in seal['inputs'].items():
        check(sha(U/f)==h, f)
    split,ids,db = [read(LIB/f) for f in ['split.json','training_ids.json','manifest.json']]
    bank = read(U/'training_bank/training.json')
    check(bank['seal']==sha(LIB/'seal.json') and ids==bank['ids']==split['retained']+split['train']
          and len(set(ids))==327 and set(HISTORY)==set(split['retained'])
          and len({db[k]['original']['sha256'] for k in ids})==327, 'training split')
    OUT.mkdir(exist_ok=True)
    (OUT/'clips').mkdir(exist_ok=True)
    with np.load(LIB/(ids[0]+'.npz')) as a:
        names=a['names'].tolist()
    mesh = avatar(names)
    model=read(HERE.parent/'configs/anon_v4.json')
    box=model['bodies']['left_ankle_roll']['colliders'][0]
    half=box['dims_usd'][0]/2
    corners=np.array([[v,-box['points_h1'][tip][0],box['points_h1'][tip][2]]
                      for tip in ('heel','toe') for v in (-half,half)])
    feet=[names.index(side+'_ankle_roll') for side in ('left','right')]
    items=[]
    max_err=0
    for k in ids:
        p=LIB/(k+'.npz')
        m=db[k]
        q=m['qa']
        check(m['group'] in ('train','retained') and not q['warnings'] and sha(p)==m['ref_hash'], k)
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
        script='loadReference('+dump(k)+','+dump(values)+');'
        path=OUT/'clips'/(k+'.js')
        path.write_text(script,encoding='utf8')
        # Exact disk round-trip at the precision used in WebGL.
        recovered=json.loads(path.read_text(encoding='utf8').split(',',1)[1][:-2])
        for field,x,dtype in [('poses',poses,'<f4'),('contact',contact,'u1'),('dyn',dyn,'u1'),('depth',depth,'<f4')]:
            check(np.array_equal(np.frombuffer(b64decode(recovered[field]),dtype),x.astype(dtype).ravel()),k+field)
        src=m['original']
        items.append(dict(id=k,title=m['name'],source=m['source'],dataset=src['dataset'],
                          tag=HISTORY.get(k,m['category']),historic=k in HISTORY,desc=src['description'],
                          fps=src['raw_fps'],first=m['first'],last=m['last'],native=t,end=end,
                          sha=m['ref_hash'],quality={j:q[j] for j in QA}))
    check(sum(i['end']+61 for i in items)==bank['shape'][0], 'bank length')
    (OUT/'catalog.js').write_text('const library='+dump(items)+';',encoding='utf8')
    (OUT/'avatar.js').write_text('const avatar='+dump(mesh)+';',encoding='utf8')
    for f in ['index.html','player.js','scene.js','style.css']:
        if (HERE/f).exists():
            shutil.copyfile(HERE/f,OUT/f)
    report=dict(source=sha(LIB/'seal.json'),visual=sha(ASSET),rig=sha(RIG),
                clips=len(items),categories=Counter(x['tag'] for x in items),
                datasets=Counter(x['dataset'] for x in items),vertices=mesh['vertexCount'],
                triangles=mesh['triangles'],frames=bank['shape'][0],maxCornerErrorMeters=max_err,
                native=sum(x['native'] for x in items),braking=sum(x['end']-x['native'] for x in items),
                hold=60*len(items),checked=['pose','contact','sole','id_ok','collision_mm','hash','split'])
    print(dump(report))
    (OUT/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':
    build()
