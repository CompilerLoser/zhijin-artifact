"""Lossless bytes from existing byte-BPE NPZ; NumPy + standard library only."""
import json, hashlib
from pathlib import Path
import numpy as np
ROOT=Path('/opt/cfp-workspace/data/intro_motivation_20261027')

def source(split):
    manifest=json.loads((ROOT/'processed/qwen/manifest.json').read_text())
    vocab=json.loads((ROOT/'qwen-tokenizer/vocab.json').read_text())
    bs=list(range(33,127))+list(range(161,173))+list(range(174,256))
    cs=bs.copy();missing=[b for b in range(256) if b not in bs]
    inverse=dict(zip(map(chr,cs+list(range(256,256+len(missing)))),bs+missing))
    table={i:bytes(inverse[c] for c in s) for s,i in vocab.items()}
    z=np.load(ROOT/f'processed/qwen/{split}.npz')
    return manifest,z,table

def document(z,table,i,eos):
    a,b=z['offsets'][i:i+2];t=z['tokens'][a:b]
    assert t[-1]==eos
    return b''.join(table[int(x)] for x in t[:-1])

def load_setting(settings_path,name):
    m=json.loads(Path(settings_path).read_text());r=next(x for x in m['settings'] if x['name']==name)
    src,z,table=source(r['split'])
    docs=[document(z,table,i,src['eos_token_id']) for i in r['document_indices']];z.close()
    for b,n,h in zip(docs,r['byte_lengths'],r['text_sha256']):
        assert len(b)==n and hashlib.sha256(b).hexdigest()==h
    arrays=[np.frombuffer(b,dtype=np.uint8) for b in docs]
    lengths=np.array([len(a) for a in arrays],dtype=np.int64)
    return dict(tokens=np.concatenate(arrays),lengths=lengths,offsets=np.r_[0,np.cumsum(lengths)],document_ids=r['document_ids'],split=r['split'])
