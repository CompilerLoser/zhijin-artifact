"""BLT no-BPE byte tokens; patch metadata intentionally absent."""
import numpy as np
from workloads.hnet.load import load_setting as load_bytes

def load_setting(settings_path,name):
    raw=load_bytes(settings_path,name)
    docs=[np.r_[np.int32(1),raw['tokens'][a:b].astype(np.int32)+4,np.int32(2)] for a,b in zip(raw['offsets'][:-1],raw['offsets'][1:])]
    lengths=np.array([len(d) for d in docs],dtype=np.int64)
    return dict(tokens=np.concatenate(docs),lengths=lengths,offsets=np.r_[0,np.cumsum(lengths)],byte_lengths=raw['lengths'],document_ids=raw['document_ids'],split=raw['split'],patch_lengths=None,entropies=None)


def load_pack(path):
    """Existing entropy JSON, or manual_fixed4.json#setting; same runtime keys."""
    import json, hashlib
    from pathlib import Path
    if '#' not in path:
        from workloads.blt.entropy_import import load_entropy_pack
        return load_entropy_pack(path)
    manifest_path,name=path.rsplit('#',1)
    manifest=json.loads(Path(manifest_path).read_text())
    if manifest['kind']=='blt-controlled-patch-layout':
        b=load_pack(manifest['base']);p=manifest['layouts'][name]
        assert len(b['lengths'])==1 and b['lengths'][0]==manifest['tokens'] and len(p)==manifest['patches']
        n=b['lengths'][0];assert p[0]==1 and min(p)>0 and sum(p)==n+1
        b['patches']=[p];b['kind']=manifest['kind'];b['scope']=manifest['scope'];b['rule']=manifest['rule']
        d=b['documents'][0];d['encoder_patch_ids']=np.searchsorted(np.cumsum(p),np.arange(n),side='right').tolist()
        d['decoder_patch_ids']=np.searchsorted(np.cumsum(p[1:]),np.arange(n),side='right').tolist()
        d['entropy_source']='none: controlled synthetic patch layout';d['scope']=manifest['scope']
        return b
    if manifest['kind']!='blt-manual-fixed4' or manifest['patch_size']!=4:raise ValueError('unsupported manual rule')
    if name not in [manifest['calibration'],*manifest.get('calibration_batches',[]),*manifest['measurement']]:raise ValueError('setting absent from manifest')
    b=load_setting(manifest['settings_path'],name)
    source=next(r for r in json.loads(Path(manifest['settings_path']).read_text())['settings'] if r['name']==name)
    b['lengths']=list(map(int,b['lengths']));patches=[];documents=[]
    for i,(a,z) in enumerate(zip(b['offsets'][:-1],b['offsets'][1:])):
        t=b['tokens'][a:z];n=len(t);p=[1]+[4]*(n//4)+([n%4] if n%4 else [])
        ends=np.cumsum(p);enc=np.searchsorted(ends,np.arange(n),side='right');dec=np.searchsorted(np.cumsum(p[1:]),np.arange(n),side='right')
        patches.append(p)
        documents.append(dict(document_id=b['document_ids'][i],text_sha256=source['text_sha256'][i],source_rows=source['source_rows'][i],
            token_sha256=hashlib.sha256(t.astype('<i4').tobytes()).hexdigest(),model_revision='unknown',entropy_source='none: manual fixed4',
            encoder_patch_ids=enc.tolist(),decoder_patch_ids=dec.tolist(),token_positions=list(range(n)),scope=manifest['scope']))
    b.update(kind=manifest['kind'],patches=patches,documents=documents,document_token_sha256=[d['token_sha256'] for d in documents],scope=manifest['scope'],rule=manifest['rule'])
    return b
