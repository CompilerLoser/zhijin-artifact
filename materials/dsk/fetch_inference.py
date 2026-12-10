import urllib.request,json,hashlib
from pathlib import Path
root=Path(__file__).parent
rev='60d8d70770c6776ff598c94bb586a859a38244f1'
files=[]
for p in ['inference/model.py','inference/kernel.py','inference/config.json','inference/README.md','inference/requirements.txt']:
 url=f'https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/resolve/{rev}/{p}'
 with urllib.request.urlopen(url,timeout=30) as r:b=r.read(2000001)
 assert len(b)<=2000000
 dest=root/p;dest.parent.mkdir(exist_ok=True);dest.write_bytes(b)
 files.append(dict(path=p,url=url,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
(root/'INFERENCE_SOURCE.json').write_text(json.dumps(dict(revision=rev,files=files),indent=2)+'\n')
print(sum(x['bytes'] for x in files))
