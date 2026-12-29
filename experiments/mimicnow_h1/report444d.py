"""Build paired holdout table after eval444d audits."""
import csv, json, hashlib
from pathlib import Path

root = Path(__file__).resolve().parents[2] / 'output/mimicnow_h1/U444d'
def read(t, name):
    return json.loads((root/t/(name+'.json')).read_text(encoding='utf8'))

def main():
    tags = ('before','final')
    data = [read(t,'summary') for t in tags]
    audits = [read(t,'audit') for t in tags]
    hashes = [hashlib.sha256(Path(s['checkpoint']).read_bytes()).hexdigest() for s in data]
    assert hashes == read('render_dance','audit')['models'][-2:]
    a,b = [s['items'] for s in data]
    assert len(a)==104 and a.keys()==b.keys() and all(x['verified'] for x in audits)
    rows = []
    for k,x in a.items():
        y = b[k]
        assert (x['group'],x['planned'],x['name']) == (y['group'],y['planned'],y['name'])
        assert audits[0]['items'][k]['ref_hash']==audits[1]['items'][k]['ref_hash']
        row = dict(key=k, group=x['group'], name=x['name'], planned=x['planned'])
        for label,v in zip(('b','c'),(x,y)):
            assert len(v['outcomes'])==16 and sum(v['outcomes'])==v['pass_rate']*16
            for field,val in dict(passes=sum(v['outcomes']),steps_mean=v['steps'],xy_m=v['xy'],q_deg=v['q'],
                                  first_steps=v['movie']['steps'],first_fail='|'.join(v['movie']['fail'])).items():
                row[label+'_'+field]=val
        row['change']=int(row['c_passes']>=8)-int(row['b_passes']>=8)
        rows.append(row)
    with (root/'paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    primary=[r for r in rows if r['group'] in ('validation','blind','historical')]
    assert len(primary)==81
    print(hashes)
    print([(r['key'],r['change']) for r in primary if r['change']])
    print('lower replica counts',[(r['key'],r['b_passes'],r['c_passes']) for r in primary if r['b_passes']>r['c_passes']])
    print('failures',[r['name'] for r in primary if r['c_passes']<8])

if __name__=='__main__':
    main()
