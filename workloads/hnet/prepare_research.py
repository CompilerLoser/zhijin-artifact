"""One predeclared four-document controlled pack; no routing/performance filter."""
import itertools,json,hashlib
from pathlib import Path
from workloads.hnet.load import ROOT,source,document

def main():
    m,z,table=source('measurement');ids=m['splits']['measurement']['article_ids']
    articles={a['id']:a for a in json.loads((ROOT/'processed/articles.json').read_text())};pool=[]
    # Exactly the existing prepare.py candidate range/filter, in source order.
    for i,id in enumerate(ids[:128]):
        if z['offsets'][i+1]-z['offsets'][i]>4096:continue
        b=document(z,table,i,m['eos_token_id']);h=hashlib.sha256(b).hexdigest()
        assert h==articles[id]['text_sha256'];b.decode('utf-8',errors='strict')
        if len(b)<=4096:pool.append((i,id,len(b),h))
    z.close()
    print('candidate_lengths',[(r[1],r[2]) for r in pool],flush=True)
    chosen=next((c for c in itertools.combinations(pool,4) if sum(r[2] for r in c)<=8192),None)
    if chosen is None:
        result=dict(status='unavailable',candidate_count=len(pool),candidate_lengths=[r[2] for r in pool],reason='No four complete documents from existing first128 candidate range fit8192 bytes; no range expansion/performance selection.')
        Path(__file__).with_name('research_settings.json').write_text(json.dumps(result,indent=2)+'\n');return
    row=dict(name='measurement_controlled4_8192',split='measurement',budget_bytes=8192,document_indices=[r[0] for r in chosen],document_ids=[r[1] for r in chosen],byte_lengths=[r[2] for r in chosen],text_sha256=[r[3] for r in chosen],source_rows=[articles[r[1]]['source_rows'] for r in chosen],bytes=sum(r[2] for r in chosen))
    result=dict(source_root=str(ROOT),selection='First lexicographic four-document combination in existing measurement candidate order with sum bytes<=8192; first128 source docs, existing <=4096 qwen-token/byte filters. No routing/performance selection.',encoding='raw UTF-8 uint8, no specials; complete reconstructed documents',candidate_count=len(pool),settings=[row])
    Path(__file__).with_name('research_settings.json').write_text(json.dumps(result,indent=2)+'\n');print(row)
if __name__=='__main__':main()
