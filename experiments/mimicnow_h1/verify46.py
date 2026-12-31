"""Final local delivery check. No simulation, training or edits to sealed inputs."""
from pool46 import W,ROOT,HERE,read,save,digest,Path,re
from freeze46 import verify
import csv
def main():
    verify()
    media=ROOT.parents[1]/'media/recordings/Anon_H1_U46'
    ui=read(ROOT.parent/'anon_reference1200_checks/ui.json')
    viewers=read(media/'verification.json')
    assert viewers['hash']==digest(W/'library/seal.json')
    assert ui['dashboard'] and ui['controls'] and not ui['errors']
    db=read(W/'library/manifest.json')
    assert set(ui['checked'])==set(db) and len(ui['checked'])==viewers['clips']==1200
    assert {f.stem for f in (media/'clips').glob('*.js')}==set(db)
    with (W/'results.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    assert len(rows)==1200 and set(r['id'] for r in rows)==set(db)
    seal=read(W/'library/seal.json')
    summary=read(W/'zero/summary.json')
    audit=read(W/'zero/audit.json')
    assert summary['dataset']==viewers['hash'] and summary['model']==seal['model']==digest(ROOT/'C1/policy1920.pt')
    assert audit['verified'] and audit['summary']==digest(W/'zero/summary.json')
    assert len(summary['items'])==len(audit['items'])==873
    assert len({m['original']['sha256'] for m in db.values()})==1200
    films={}
    for g,keys in read(W/'cuts.json').items():
        v=read(W/('render_'+g)/'audit.json')
        assert v['model']==summary['model'] and v['resolution']==[1280,720] and v['fps']==30 and not v['audio']
        assert digest(media/(g+'.mp4'))==v['sha256']
        assert len(keys)==20 and keys==[t['key'] for t in v['timeline']]
        assert all(t['columns'][1]['steps']==summary['items'][t['key']]['durations'][0] for t in v['timeline'])
        assert v['frames']==sum(t['frames'] for t in v['timeline'])
        films[g]=dict(frames=v['frames'],seconds=v['frames']/30,sha256=v['sha256'])
    doc=HERE/'36-u46.md'
    for link in re.findall(r'\]\((.*?)\)',doc.read_text(encoding='utf8')):assert (HERE/link).is_file(),link
    print(films)
    save(W/'delivery.json',dict(films=films,seal=viewers['hash'],viewer=viewer_hashes(media),ui=digest(ROOT.parent/'anon_reference1200_checks/ui.json'),document=digest(doc)))
def viewer_hashes(media):
    return {p.name:digest(p) for p in media.iterdir() if p.is_file() and p.suffix!='.mp4'}
if __name__=='__main__':main()
