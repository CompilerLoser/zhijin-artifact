"""Fixed source-order complete-doc packs; no route or performance selection."""
import json,hashlib
from pathlib import Path
from workloads.hnet.load import ROOT,source,document

def main():
 articles={a['id']:a for a in json.loads((ROOT/'processed/articles.json').read_text())};pools={};rows=[]
 for split in ['measurement','calibration']:
  m,z,table=source(split);pool=[]
  for i,id in enumerate(m['splits'][split]['article_ids'][:128]):
   if z['offsets'][i+1]-z['offsets'][i]>4096:continue
   b=document(z,table,i,m['eos_token_id']);h=hashlib.sha256(b).hexdigest()
   assert h==articles[id]['text_sha256'];b.decode('utf-8',errors='strict')
   if 4<=len(b)<=4096:pool.append((i,id,len(b),h))
  z.close();pools[split]=pool
  groups=[pool[:4],pool[4:8]] if split=='measurement' else [pool[:4]]
  for j,group in enumerate(groups):
   assert len(group)==4
   rows.append(dict(name=f'{split}_fourdoc_{j}',split=split,budget_bytes=16384,document_indices=[v[0] for v in group],document_ids=[v[1] for v in group],byte_lengths=[v[2] for v in group],text_sha256=[v[3] for v in group],source_rows=[articles[v[1]]['source_rows'] for v in group],bytes=sum(v[2] for v in group)))
 hashes=[set(r['text_sha256']) for r in rows];assert all(not hashes[i]&hashes[j] for i in range(len(rows)) for j in range(i))
 out=dict(source_root=str(ROOT),selection='Existing first128 per-split candidate policy: <=4096 qwen tokens including EOS,4..4096 decoded bytes. Source-order first4 then next4 measurement, first4 calibration. No truncation/route/performance selection.',encoding='Complete UTF-8 uint8, no specials',domain=dict(max_tokens=16384,max_doc_bytes=4096),candidate_lengths={k:[v[2] for v in vs] for k,vs in pools.items()},selected_duplicate_hashes=False,settings=rows)
 Path(__file__).with_name('multidoc_settings.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
