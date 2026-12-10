import json,hashlib
from pathlib import Path
from load import ROOT,source,document
articles={a['id']:a for a in json.loads((ROOT/'processed/articles.json').read_text())}
settings=[]
for split in ('calibration','measurement'):
    m,z,table=source(split); ids=m['splits'][split]['article_ids']
    pool=[]
    for i,id in enumerate(ids[:128]):
        if z['offsets'][i+1]-z['offsets'][i]>4096:continue
        b=document(z,table,i,m['eos_token_id']);h=hashlib.sha256(b).hexdigest()
        assert h==articles[id]['text_sha256'];b.decode('utf-8',errors='strict')
        if len(b)<=4096:pool.append((i,id,len(b),h))
    z.close()
    for budget in (2048,4096):
        chosen=[];total=0
        for row in pool:
            if total+row[2]<=budget:chosen.append(row);total+=row[2]
        assert chosen
        settings.append(dict(name=f'{split}_{budget}',split=split,budget_bytes=budget,document_indices=[r[0] for r in chosen],document_ids=[r[1] for r in chosen],byte_lengths=[r[2] for r in chosen],text_sha256=[r[3] for r in chosen],source_rows=[articles[r[1]]['source_rows'] for r in chosen],bytes=total))
output=dict(source_root=str(ROOT),selection='first-fit original order among first 128 split documents; complete UTF-8 text; no truncation',encoding='raw UTF-8 uint8; no BOS/EOS; document resets via offsets',settings=settings)
Path(__file__).with_name('settings.json').write_text(json.dumps(output,indent=2)+'\n')
for r in settings:print(r['name'],r['bytes'],r['document_ids'])
