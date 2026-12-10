import json,statistics
from pathlib import Path
p=Path(__file__).parent/'result-1785096';checks=json.loads((p/'checks.json').read_text());rows=[]
for c in checks:
 if c['skew']:continue
 totals={};logical={};calls={}
 for r in c['ranks']:
  for e in r['communication']:
   key=e['name'];logical[key]=logical.get(key,0)+e['bytes'];calls[key]=calls.get(key,0)+1
   if 'remote_send_bytes' in e:totals[key]=totals.get(key,0)+e['remote_send_bytes']
 timing=json.loads((p/(str(c['width'])+'-'+str(c['dim'])+'-'+c['setting']+'-times.json')).read_text());ts=[x['max_rank_ms'] for x in timing['times'] if x['mode']==c['mode']]
 rows.append(dict(width=c['width'],dim=c['dim'],setting=c['setting'],n=c['n'],mode=c['mode'],median_ms=statistics.median(ts),min_ms=min(ts),max_ms=max(ts),remote_payload_bytes=totals,collective_operand_bytes_sum_ranks=logical,call_count_sum_ranks=calls,work=[r['work'] for r in c['ranks']]))
(p/'summary.json').write_text(json.dumps(rows,indent=2))
for x in rows:
 print(x['width'],x['dim'],x['n'],x['mode'],round(x['median_ms'],3),x['remote_payload_bytes'])
