import importlib.util,importlib.metadata as md,json,hashlib,os
from pathlib import Path
r={'modules':{},'versions':{},'sources':{}}
for name in ['torch','einops','transformer_engine','flash_attn','megatron']:
 try:s=importlib.util.find_spec(name);r['modules'][name]=None if s is None else s.origin
 except Exception as e:r['modules'][name]=repr(e)
for name in ['torch','einops','transformer_engine','transformer_engine_cu12','transformer_engine_torch','flash-attn','megatron-core']:
 try:r['versions'][name]=md.version(name)
 except Exception as e:r['versions'][name]=str(e)
root=Path(os.environ['CFP_MEGATRON_ROOT'])
for rel in ['megatron/core/transformer/dot_product_attention.py','megatron/core/transformer/dot_product_attention_context_parallel.py','megatron/core/extensions/transformer_engine.py','megatron/core/parallel_state.py']:
 p=root/rel;r['sources'][rel]={'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
try:
 from megatron.core.transformer.dot_product_attention import DotProductAttention
 from megatron.core.transformer.transformer_config import TransformerConfig
 r['native_import']='PASS'
except Exception as e:r['native_import']=repr(e)
print(json.dumps(r,indent=2))
