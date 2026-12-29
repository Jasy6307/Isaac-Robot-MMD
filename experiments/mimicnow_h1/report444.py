"""Publish paired before/after results for the 222 audited U4.4.4 references."""
import argparse
import csv
from html import escape
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np
from scipy.spatial.transform import Rotation

from audit444 import BASE, EVAL, GUARDS, REPS, cohort, digest, read, require, save
from eval443 import MODEL, reference

LABELS = dict(old='既有动作 · 旧参考', fix='既有动作 · 新参考',
              raw='先导动作 · 基础 IK', new='先导动作 · 新参考')
CAUSES = dict(termination='提前终止', tracking='跟踪超限', finish='收尾超限')


def mean_steps(x, n):
    """Equal weight per origin. Stop at the first height violation, inclusively."""
    return float(np.mean([x[:length, j].mean(dtype=np.float64) for j, length in enumerate(n)]))


def measure(folder, key, item, ref, common):
    """Pelvis tilt is the angle between measured and desired gravity in local axes."""
    path = folder/(key+'.npz')
    require(digest(path) == item['sha256'], f'Changed trajectory: {path}')
    n = item['durations']
    with np.load(path, allow_pickle=False) as f:
        z, qerr, states = f['roots'], f['qerr'], f['states']
    q = z[:, :, [4, 5, 6, 3]].reshape(-1, 4)
    up = Rotation.from_quat(q).as_matrix()[:, 2, :].reshape(len(z), REPS, 3)
    desired = ref[:, 9:12].astype(float)
    desired /= np.linalg.norm(desired, axis=1, keepdims=True)
    tilt = np.rad2deg(2*np.arcsin((np.linalg.norm(up-desired[:, None], axis=-1)/2).clip(0, 1)))
    xy = np.linalg.norm(z[:, :, :2]-ref[:, None, :2], axis=2)*100
    twist = np.rad2deg(np.abs(states[1:, [28, 41]]-ref[:n[0], [33, 46]])).mean(1)
    return dict(passes=sum(item['outcomes']), complete=sum(not t for t in item['terminated']),
                first=int(item['first']), steps=item['steps'], step_fraction=item['steps']/item['planned'],
                xy_cm=item['xy']*100, q_deg=item['q'], tilt_deg=mean_steps(tilt, n),
                twist_deg_first=float(twist.mean()), paired_tilt_deg=mean_steps(tilt, common),
                paired_xy_cm=mean_steps(xy, common), paired_q_deg=mean_steps(qerr, common),
                paired_twist_deg_first=float(twist[:common[0]].mean()),
                **{c: item['failure_counts'].get(c, 0) for c in CAUSES})


def paired(folder, key, meta, plan, baseline, audit):
    prefix, k = key.split('_')
    a, b = baseline['items'][key], audit['items'][key]
    require(a['ref_hash'] == b['ref_hash'] == plan[key]['ref_hash'] and a['slot'] == b['slot']
            and a['planned'] == b['planned'], f'{key} unpaired reference')
    common = np.minimum(a['durations'], b['durations'])
    ref = reference(plan[key])[1:]
    row = dict(key=key, id=k, name=meta['name'], version=prefix, source=meta['source'],
               category=meta['category'], ref_hash=a['ref_hash'], planned=a['planned'],
               common_fraction=float(np.mean(common)/a['planned']))
    for side, path, item in [('a', BASE/'eval', a), ('b', folder, b)]:
        row.update({side+'_'+s: v for s, v in measure(path, key, item, ref, common).items()})
    row['delta'] = (row['b_passes']-row['a_passes'])/REPS
    row['gained'] = int(row['b_passes'] >= 8 > row['a_passes'])
    row['lost'] = int(row['a_passes'] >= 8 > row['b_passes'])
    return row


def aggregate(rows):
    group = dict(n=len(rows), trajectories=len(rows)*REPS,
                 positive_drop=float(np.mean([max(0., -r['delta']) for r in rows])),
                 positive_gain=float(np.mean([max(0., r['delta']) for r in rows])),
                 common_fraction=float(np.mean([r['common_fraction'] for r in rows])))
    for tag in ('gained', 'lost'):
        group[tag] = [r['id'] for r in rows if r[tag]]
    for tag, sign in (('decreased', -1), ('increased', 1)):
        group[tag] = [r['id'] for r in rows if r['delta']*sign > 0]
    for p in ('a_', 'b_'):
        group[p+'majority'] = sum(r[p+'passes'] >= 8 for r in rows)
        group[p+'all16'] = sum(r[p+'passes'] == REPS for r in rows)
        group[p+'failed'] = [r['id'] for r in rows if r[p+'passes'] < 8]
        for key in ['passes', 'complete', 'first', *CAUSES]:
            group[p+key] = sum(r[p+key] for r in rows)
        for key in ['passes', 'complete']:
            group[p+key+'_rate'] = group[p+key]/group['trajectories']
        for key in ('step_fraction', 'xy_cm', 'q_deg', 'tilt_deg', 'twist_deg_first',
                    'paired_tilt_deg', 'paired_q_deg', 'paired_xy_cm', 'paired_twist_deg_first'):
            group[p+key] = float(np.mean([r[p+key] for r in rows]))
    return group


def summarize(rows):
    groups = {p: aggregate([r for r in rows if r['version'] == p]) for p in LABELS}
    checks = dict(old_86=groups['old']['b_majority'] >= 86,
                  old_drop_le_1pp=groups['old']['positive_drop'] <= .01,
                  no_old_loss=not groups['old']['lost'],
                  fix_80=groups['fix']['b_majority'] >= 80,
                  new_16=groups['new']['b_majority'] >= 16)
    checks['this_evaluation'] = all(checks.values())
    return dict(groups=groups, checks=checks, definitions=dict(
        a='Frozen U4.4.2b CL36 from U443.', b='One U4.4.4 candidate for all reference variants.',
        threshold='8/16, including ties. The checks only apply to this evaluation.',
        positive_drop='Mean over all motions of max((before passes - after passes)/16, 0).',
        errors='Mean over executed steps including terminal step, then origins, then motions.',
        tilt_deg='Angle between local gravity axes from measured and desired pelvis orientations.',
        twist_deg_first='Mean absolute error for q[15,28], first replica only.',
        paired='Each comparison uses the common prefix per matching origin. Later steps excluded.',
        failures='Termination, tracking and finish counts overlap. Finish only for completed runs.'))


def href(target, base):
    return quote(Path(os.path.relpath(target, base)).as_posix(), safe='/-_.')


def fmt(before, after, style='.2f'):
    return f'{before:{style}} → <b>{after:{style}}</b>'


def detail(row, folder, plan, before, after):
    k = row['key']
    delta = row['b_passes'] - row['a_passes']
    label = ('转为通过' if row['gained'] else '转为失败' if row['lost'] else
             '保持通过' if row['b_passes'] >= 8 else '仍未通过')
    attrs = ' '.join(s for s, yes in (
        ('pass', row['b_passes'] >= 8), ('fail', row['b_passes'] < 8),
        ('gain', row['gained']), ('loss', row['lost']), ('down', delta < 0), ('up', delta > 0),
        *((c, row['b_'+c]) for c in CAUSES)) if yes)

    def line(tag, item, path):
        r = item['items'][k]
        link = href(path/(k+'.npz'), folder.parent)
        bits = []
        for i, (d, causes) in enumerate(zip(r['durations'], r['reasons'])):
            reason = '、'.join(CAUSES[c] for c in causes) or '通过'
            bits.append(f'<span class="{"bad" if causes else "ok"}" title="第 {i+1} 次 · {reason}">'
                        f'{i+1} · {d} 步 · {reason}</span>')
        return (f'<p><a href="{link}">{tag}实测 NPZ</a>　{sum(r["outcomes"])}/16 次通过</p>'
                f'<div class="trials">{"".join(bits)}</div>')

    def cell(field):
        return fmt(row['a_'+field], row['b_'+field])

    gallery = folder.parent.parents[2]/'media/recordings/Anon_H1_U444/index.html'
    replay = (f'<a href="{href(gallery,folder.parent)}#{row["id"]}">观看这条四列实测</a>　'
              if gallery.is_file() else '')
    return f'''<details id="{k}" data-group="{row['version']}" data-match="{attrs}" data-delta="{delta}">
<summary><span><small>{LABELS[row['version']]}</small><br><strong>{row['id']}</strong>　{escape(row['name'])}</span>
<span class="{'ok' if row['b_passes']>=8 else 'bad'}">{label}<br>{fmt(row['a_passes'],row['b_passes'],'d')} / 16</span>
<span>跑完<br>{fmt(row['a_complete'],row['b_complete'],'d')} / 16</span>
<span>骨盆倾角差<br>{cell('paired_tilt_deg')}°</span>
<span>前臂角度差<br>{cell('paired_twist_deg_first')}°</span></summary>
<section><p>{replay}<a href="#{k}">{k}</a>　来源 {escape(row['source'])}　<a href="{href(plan[k]['path'], folder.parent)}">参考 NPZ</a>　
计划 {row['planned']-60} 步动作及 60 步保持　共同执行比例 {row['common_fraction']:.1%}</p>
<p>共同步段平均水平误差 {cell('paired_xy_cm')} cm　平均关节误差 {cell('paired_q_deg')}°</p>
{line('原 L',before,BASE/'eval')}{line('适配 L',after,folder)}</section></details>'''


def render(folder, packet, rows, plan, before, after, checkpoint):
    totals = []
    for p, g in packet['groups'].items():
        totals.append(f'''<tr><th>{LABELS[p]}</th>
<td>{fmt(g['a_majority'], g['b_majority'], 'd')} / {g['n']}</td>
<td>{fmt(g['a_passes_rate'], g['b_passes_rate'], '.1%')}</td>
<td>{fmt(g['a_complete_rate'], g['b_complete_rate'], '.1%')}</td>
<td>{fmt(g['a_paired_tilt_deg'], g['b_paired_tilt_deg'])}°</td>
<td>{fmt(g['a_paired_twist_deg_first'], g['b_paired_twist_deg_first'])}°</td>
<td>+{len(g['gained'])} / −{len(g['lost'])}</td></tr>''')
    links = [('逐项 CSV',folder.parent/'paired.csv'), ('汇总 JSON',folder.parent/'comparison.json'),
             ('验收审计',folder/'audit.json'), ('冻结权重',checkpoint)]
    videos = folder.parent.parents[2]/'media/recordings/Anon_H1_U444'
    if (videos/'index.html').is_file():
        links[:0] = [('111 条分段播放',videos/'index.html'), ('73 秒总览',videos/'compare.mp4')]
    elif videos.is_dir():
        links += [(p.name,p) for p in sorted(videos.glob('*.mp4'))]
    buttons = '　'.join(f'<a href="{href(p,folder.parent)}">{escape(t)}</a>' for t, p in links)
    options = ''.join(f'<option value="{k}">{name}</option>' for k, name in LABELS.items())
    cards = ''.join(detail(r, folder, plan, before, after) for r in rows)
    status = '本次各项达标' if packet['checks']['this_evaluation'] else '本次未全部达标'
    return TEMPLATE.replace('@@TITLE@@', f'''<h1>爱音 H1　姿态适配验收</h1>
<p>{buttons}</p><p>原 L（U4.4.2b 第 36 轮） → 适配 L（U4.4.4）　权重 SHA-256 <code>{after['model']}</code></p>
<div class="scroll"><table><thead><tr><th>参考版本</th><th>动作通过</th><th>单次通过率</th><th>跑完率</th>
<th>骨盆倾角差</th><th>前臂角度差</th><th>转通过 / 转失败</th></tr></thead><tbody>{''.join(totals)}</tbody></table></div>
<p><b>{status}</b>　旧版 87 条平均正向遗忘 {packet['groups']['old']['positive_drop']*100:.3f} 个百分点。
旧版至少 86 条，已通过动作无丢失，遗忘 ≤1 个百分点，新版至少 80 条，新先导至少 16 条。连续两次达标需另查训练记录。</p>''').replace(
        '@@OPTIONS@@', options).replace('@@CARDS@@', cards)


TEMPLATE = '''<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>爱音 H1 · U4.4.4 同权重验收</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1250px;padding:24px;color:#203347;background:#f2f6fa;font:15px/1.6 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
h1{margin:0;font-size:28px}a,strong{color:#145697}small,p{color:#505f70}code{overflow-wrap:anywhere}b{color:#102941}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;background:white}td,th{padding:10px;text-align:right;border-bottom:1px solid #dce4ee}th:first-child{text-align:left}thead{background:#153650;color:white}
nav{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:12px 0;background:#f2f6fa;position:sticky;top:0}
input,select,button{padding:8px;border:1px solid #bccbdc;border-radius:5px;background:white;font:inherit}
details{border:1px solid #dce4ee;margin:7px 0;background:white;border-radius:8px;scroll-margin-top:140px}details[open]{border-color:#799fbe}
summary{display:grid;grid-template-columns:2fr repeat(4,1fr);padding:12px 16px;gap:10px;cursor:pointer}
summary:hover{background:#eaf2ff}summary span:not(:first-child){text-align:right}
section{padding:0 16px 15px}.ok,.ok b{color:#067759}.bad,.bad b{color:#b03821}
.trials{display:grid;grid-template-columns:repeat(auto-fit,minmax(235px,1fr));gap:6px}
.trials span{background:#f2f6fa;padding:4px 8px;font-size:13px}
@media(max-width:800px){body{padding:12px;font-size:14px}summary{grid-template-columns:repeat(2,1fr)}summary span:first-child{grid-column:1/-1}nav{position:static}}
</style>
@@TITLE@@
<p>111 个训练来源，每个来源有两份参考，按 16 个匹配场景位置复测。每条至少 8 次通过即达标。
提前终止与跟踪超限可重叠，收尾只检查跑完的轨迹。先导基础 IK 仅作对照。</p>
<p>为避免不同终止时间影响比较，角度与位置只比较同一参考下两策略共同执行的步段。骨盆倾角差取局部重力向量夹角，
不计航向。前臂角度差只取首个场景位置两侧扭转角的平均绝对误差。展开条目可核对每个位置的步数和原因。</p>
<nav><input id="q" aria-label="搜索" placeholder="动作编号、名称或来源">
<select id="g" aria-label="参考分组"><option value="">全部参考</option>@@OPTIONS@@</select>
<select id="s" aria-label="验收结果"><option value="">全部结果</option>
<option value="fail">适配后未通过</option><option value="pass">适配后通过</option>
<option value="gain">转为通过</option><option value="loss">转为失败</option>
<option value="up">通过率上升</option><option value="down">通过率下降</option>
<option value="termination">适配后有提前终止</option><option value="tracking">适配后有跟踪超限</option><option value="finish">适配后有收尾超限</option>
</select><button id="clear">清空筛选</button><span id="n"></span></nav>
<main>@@CARDS@@</main>
<script>
const el=id=>document.getElementById(id), rows=[...document.querySelectorAll('details')]
function filter(){
 let n=0, q=el('q').value.trim().toLowerCase(), g=el('g').value, s=el('s').value
 for(const r of rows){
  r.hidden=!!((g&&g!==r.dataset.group)||(s&&!r.dataset.match.split(' ').includes(s))||
   (q&&!r.textContent.toLowerCase().includes(q)))
  if(!r.hidden)n++
 }
 el('n').textContent=n+' / '+rows.length+' 份参考'
}
function reset(){for(const k of ['q','g','s'])el(k).value='';filter()}
function jump(){const r=el(location.hash.slice(1));if(r&&rows.includes(r)){reset();r.open=true;r.scrollIntoView()}}
for(const k of ['q','g','s'])el(k).oninput=filter
el('clear').onclick=reset;window.addEventListener('hashchange',jump);filter();jump()
</script></html>'''


def publish(folder):
    sets, manifest, baseline = cohort()
    summary = read(folder/'summary.json')
    audit = read(folder/'audit.json')
    plan = read(folder/'plan.json')
    checkpoint = Path(summary['checkpoint'])
    require(audit['verified'] and audit['baseline'] == GUARDS and audit['model'] == digest(checkpoint)
            == summary['model'] and audit['plan'] == digest(folder/'plan.json') == summary['plan']
            and digest(folder/'summary.json') == audit['summary'], 'Changed acceptance')
    keys = [p+'_'+k for p in sets for k in sets[p]]
    require(set(keys) == set(plan) == set(audit['items']), 'Unexpected evaluation cohort')
    rows = [paired(folder, key, manifest[key.split('_')[1]], plan, baseline, audit) for key in keys]
    packet = dict(**summarize(rows), audit=digest(folder/'audit.json'), baseline=MODEL,
                  model=audit['model'], script=digest(Path(__file__)))
    html = render(folder, packet, rows, plan, baseline, audit, checkpoint)
    save(folder.parent/'comparison.json', packet)
    with (folder.parent/'paired.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder.parent/'index.html').write_text(html, encoding='utf8')
    for name, g in packet['groups'].items():
        print(name, g['a_majority'], '->', g['b_majority'], '/', g['n'],
              'complete %.2f%%' % (100*g['b_complete_rate']), 'drop %.3f pp' % (100*g['positive_drop']),
              'failed', g['b_failed'])
    print(packet['checks'], folder.parent/'index.html', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=EVAL)
    publish(parser.parse_args().out.resolve())
