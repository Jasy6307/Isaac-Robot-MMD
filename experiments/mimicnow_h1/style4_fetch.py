"""100STYLE BVH member downloader. Verify every selected member against the Zenodo ZIP directory."""
from pathlib import Path
import zipfile, subprocess, zlib, struct, json, concurrent.futures as cf

HERE=Path(__file__).resolve().parents[2]/'output/mimicnow_h1/U4source/STYLE'
RECORD='https://zenodo.org/api/records/8127870'
URL=RECORD+'/files/100STYLE.zip/content'
CREDIT='The 100STYLE Dataset - Ian Mason'
CHOICE=[
    ('Waving_ID','原地挥手'),
    ('Akimbo_ID','叉腰站立'),
    ('ArmsAboveHead_ID','双臂上举站立'),
    ('Balance_ID','伸臂平衡站立'),
    ('Punch_ID','拳击待机'),
    ('Neutral_FW','自然前行'),
    ('ArmsBehindBack_FW','背手前行'),
    ('SwingShoulders_FW','摆肩前行'),
    ('BentKnees_FW','屈膝前行'),
    ('March_FW','行进踏步'),
    ('Neutral_BW','自然后退'),
    ('RaisedLeftArm_BW','左臂抬起后退'),
    ('ArmsFolded_SW','抱臂侧移'),
    ('TogetherStep_SW','并步侧移'),
    ('Neutral_TR1','自然步态转换'),
]

def fetch(url,limit,start=0):
    cmd=['curl.exe','-sfSL','--retry','3','--retry-delay','4','--max-time','65','--max-filesize',str(limit)]
    if start:cmd+=['-r',f'{start}-{start+limit-1}']
    data=subprocess.run(cmd+[url],check=True,stdout=subprocess.PIPE).stdout
    if start and len(data)!=limit:raise RuntimeError('Incomplete byte range')
    return data

def main():
    HERE.mkdir(exist_ok=True,parents=True)
    raw=HERE/'raw'
    raw.mkdir(exist_ok=True)
    meta=HERE/'zenodo.json'
    if not meta.exists():meta.write_bytes(fetch(RECORD,2**20))
    size=next(f['size'] for f in json.loads(meta.read_bytes())['files'] if f['key']=='100STYLE.zip')
    central=HERE/'directory.zip'
    if not central.exists():central.write_bytes(fetch(URL,512*1024,size-512*1024))
    with zipfile.ZipFile(central) as zf:
        members={Path(f.filename).name:f for f in zf.infolist() if f.filename.startswith('100STYLE/')}
    def retrieve(key):
        f=members[key]
        target=raw/key
        offset=f.header_offset+size-central.stat().st_size
        if target.exists():
            b=target.read_bytes()
        else:
            piece=fetch(URL,f.compress_size+1024,offset)
            assert piece[:4]==b'PK\x03\x04' and f.compress_type==zipfile.ZIP_DEFLATED
            name_len,extra_len=struct.unpack_from('<HH',piece,26)
            assert piece[30:30+name_len].decode()==f.filename
            start=30+name_len+extra_len
            b=zlib.decompress(piece[start:start+f.compress_size],-15)
        assert len(b)==f.file_size and zlib.crc32(b)==f.CRC
        if not target.exists():target.write_bytes(b)
        print(key,len(b),'CRC OK',flush=True)
    tasks=['Frame_Cuts.csv']+[k+'.bvh' for k,_ in CHOICE]
    with cf.ThreadPoolExecutor(3) as ex:
        for result in ex.map(retrieve,tasks):pass

if __name__=='__main__':main()
