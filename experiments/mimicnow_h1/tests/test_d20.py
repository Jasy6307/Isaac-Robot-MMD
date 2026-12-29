import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from src.d20_loop import Replay
from src.d20_monitor import dashboard


class DashboardTests(unittest.TestCase):
    def test_merge_and_escape(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for i in (2,1):
                d=root/f'run{i}'
                d.mkdir()
                event=dict(ts=i,note='</script>',run=d.name)
                (d/'events.jsonl').write_text(json.dumps(event)+'\n{',encoding='utf8')
            dashboard(root)
            html=(root/'dashboard.html').read_text(encoding='utf8')
            self.assertEqual(html.count('</script>'),1)
            payload=html.split('const rows=')[1].split(';\n')[0]
            rows=json.loads(payload)
            self.assertEqual([x['ts'] for x in rows],[1,2])
            self.assertEqual(rows[0]['note'],'</script>')


class ReplayTests(unittest.TestCase):
    def block(self,offset=0):
        t=torch.arange(60)[:,None]
        episode=torch.stack([t[:,0]//23,t[:,0]//20,t[:,0]//40],1)
        return dict(episode=episode,stamp=offset+t*3+torch.arange(3)[None])

    def test_no_reset_boundary(self):
        replay=Replay(2)
        b=self.block()
        replay.push(b)
        for w in [5,20]:
            ids=b[w]
            expected=[i*3+j for i in range(61-w) for j in range(3)
                      if len(b['episode'][i:i+w,j].unique())==1]
            self.assertEqual(ids.tolist(),expected)
            times,ep=replay.sample(4096,w,('stamp','episode'))
            self.assertTrue((times.diff(dim=0)==3).all())
            self.assertTrue((ep==ep[0]).all())

    def test_eviction(self):
        replay=Replay(2)
        for i in range(3):
            replay.push(self.block(1000*i))
        self.assertEqual(len(replay.blocks),2)
        for _ in range(10):
            self.assertGreaterEqual(replay.sample(128,20,('stamp',))[0].min().item(),1000)

    def test_too_short(self):
        b=self.block()
        b['episode']=b['stamp']
        with self.assertRaises(RuntimeError):
            Replay(1).push(b)
