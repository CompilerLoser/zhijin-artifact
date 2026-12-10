"""Use the frozen complete mainline configuration function; never infer dimensions."""
import json,hashlib
from pathlib import Path
from configuration_snapshot import research_wide
HERE=Path(__file__).resolve().parent
def config(name):
    c=json.loads((HERE/'reference_metadata.json').read_text())['configuration']
    c.update(experts=8,active_experts=2,vocab_size=129280,compute_dtype='float32')
    if name=='wide128':c=research_wide(c,'float32')
    elif name!='small32':raise ValueError(name)
    return c
def identity(c):
    return hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()
