"""Pinned published-tiny-trace adapter; no entropy model is loaded or run."""
import json,hashlib
from pathlib import Path
import numpy as np

def load_published(materials_path):
    root=Path(materials_path);provenance=json.loads((root/'PUBLISHED_TRACE.json').read_text())
    for f in provenance['files']:
        assert hashlib.sha256((root/f['path']).read_bytes()).hexdigest()==f['sha256']
    table=json.loads((root/'fixtures/tokens_with_entropies.json').read_text())
    figure=json.loads((root/'plot_data/entropy_figure.json').read_text());assert table==json.loads(figure['dataframe_json'])
    def column(name,dtype):return np.array([v for k,v in sorted(table[name].items(),key=lambda x:int(x[0]))],dtype=dtype)
    tokens=column('token_ids',np.int64);entropy=column('entropies',np.float64);n=len(tokens);threshold=figure['threshold']
    assert tokens[0]==1 and tokens[-1]==2 and np.all((tokens[1:-1]>=4)&(tokens[1:-1]<=259))
    raw=bytes((tokens[1:-1]-4).tolist());assert raw.decode('utf-8')==figure['text']
    starts=column('start',np.int64);assert np.array_equal(starts,np.r_[1,(entropy>threshold)[:-1]])
    # Exact fixed official find_entropy_patch_start_ids policy: force [0,1],
    # threshold entropies[1:], shift by2, retain the prediction for next slot.
    start_ids=np.r_[0,1,np.where(entropy[1:]>threshold)[0]+2]
    lengths=np.diff(np.r_[start_ids,n+1]);assert min(lengths)>0 and lengths[0]==1 and lengths.sum()==n+1
    enc=np.searchsorted(np.cumsum(lengths),np.arange(n),side='right')
    dec=np.searchsorted(np.cumsum(lengths[1:]),np.arange(n),side='right')
    assert np.array_equal(enc,column('patch',np.int64))
    assert np.all(np.cumsum(lengths)[dec]-1<=np.arange(n))
    return dict(kind='published-tiny-trace',tokens=tokens,lengths=np.array([n]),patches=[lengths.tolist()],encoder_patch_ids=enc,decoder_patch_ids=dec,
                threshold=threshold,entropy=entropy,token_sha256=hashlib.sha256(tokens.astype('<i4').tobytes()).hexdigest(),provenance=provenance,
                scope='Official published trace; exact producing checkpoint unknown. Not locally inferred entropy, representative workload, or pretrained model execution.')


def load_published_pack(materials_path,copies=1):
    """Repeated complete official trace solely for semantic document-reset fixtures."""
    if copies not in (1,2):raise ValueError('This semantic fixture supports one or two copies only')
    trace=load_published(materials_path)
    return dict(kind='published-trace' if copies==1 else 'repeated-published-trace-semantic-fixture',
                tokens=np.tile(trace['tokens'],copies),lengths=[len(trace['tokens'])]*copies,
                patches=[list(trace['patches'][0]) for _ in range(copies)],
                document_token_sha256=[trace['token_sha256']]*copies,
                repeated_document=copies>1,scope=trace['scope']+' Repeated copies are not independent measurement samples.')
