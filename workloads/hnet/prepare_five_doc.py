"""Fixed source-order complete-doc packs; no route or performance selection."""
import json,hashlib
from pathlib import Path
from workloads.hnet.load import ROOT,source,document

def main():
 articles={a['id']:a for a in json.loads((ROOT/'processed/articles.json').read_text())};m,z,table=source('measurement');pool=[]
 for i,id in enumerate(m['splits']['measurement']['article_ids'][:128]):
  if z['offsets'][i+1]-z['offsets'][i]>4096:continue
  b=document(z,table,i,m['eos_token_id']);h=hashlib.sha256(b).hexdigest();assert h==articles[id]['text_sha256'];b.decode('utf-8',errors='strict')
  if 4<=len(b)<=4096:pool.append((i,id,len(b),h))
 z.close();chosen=sorted(sorted(pool,key=lambda x:(x[2],x[0]))[:5],key=lambda x:x[0]);assert len(chosen)==5 and sum(x[2] for x in chosen)<=16384
 rows=[]
 for j,group in enumerate([chosen,list(reversed(chosen))]):
  rows.append(dict(name=f'measurement_controlled5_{j}',split='measurement',budget_bytes=16384,document_indices=[x[0] for x in group],document_ids=[x[1] for x in group],byte_lengths=[x[2] for x in group],text_sha256=[x[3] for x in group],bytes=sum(x[2] for x in group),source_rows=[articles[x[1]]['source_rows'] for x in group]))
 out=dict(source_root=str(ROOT),selection='Controlled short-doc setting:existing measurement first128 policy;select shortest5(length/source-index tie),restore original global order forpack0;pack1 declaredreverse.Samefive documents,not independent datasets.No performance/route filter.',encoding='complete UTF-8 uint8,no specials',domain=dict(max_tokens=16384,max_doc_bytes=4096),settings=rows)
 Path(__file__).with_name('five_doc_settings.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
