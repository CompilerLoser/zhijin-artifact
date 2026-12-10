"""Bounded official source collection; no environments, weights or history."""
import urllib.request,json,hashlib
from pathlib import Path
ROOT=Path(__file__).parent; total=0

def get(url):
    global total
    with urllib.request.urlopen(url,timeout=30) as r: b=r.read(2_000_001)
    if len(b)>2_000_000: raise ValueError('Individual file limit')
    total+=len(b)
    if total>100_000_000:raise ValueError('Download budget')
    return b
for name,repo,rev,prefix in [('hnet','goombalab/hnet','main','hnet/'),('blt','facebookresearch/blt','bbc205c2b7feae2b66c3c76912432002285db559','bytelatent/')]:
    dest=ROOT/name
    try:
        if rev=='main': rev=json.loads(get(f'https://api.github.com/repos/{repo}/commits/main'))['sha']
        (dest/'REVISION.txt').write_text(repo+' '+rev+'\n')
        tree=json.loads(get(f'https://api.github.com/repos/{repo}/git/trees/{rev}?recursive=1'))['tree']
        files=[]
        for entry in tree:
            p=entry['path']
            if entry['type']!='blob':continue
            if not ((p.startswith(prefix) and p.endswith('.py')) or (p.startswith('configs/') and p.endswith(('.json','.yaml','.yml'))) or p in ('LICENSE','README.md','pyproject.toml','requirements.txt')):continue
            target=dest/p;url=f'https://raw.githubusercontent.com/{repo}/{rev}/{p}'
            b=target.read_bytes() if target.exists() else get(url)
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(b)
            files.append(dict(path=p,url=url,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
        (dest/'SOURCE.json').write_text(json.dumps(dict(repository=repo,commit=rev,files=files),indent=2)+'\n')
        print(name,rev,len(files),flush=True)
    except Exception as e:
        (dest/'BLOCKER.txt').write_text(str(e)+'\n');print(name,str(e),flush=True)
print('Downloaded bytes',total)
