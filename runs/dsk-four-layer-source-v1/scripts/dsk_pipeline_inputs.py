"""Only the two existing complete-document pairs used by PP diagnostics."""
import hashlib
import numpy as np
from scripts.check_dsk_lm import batches
from scripts.bench_dsk_local import ROOT
from workloads.dsk.load import load_setting
def load_pair(name):
 if name=='complete_640_1082':return batches()
 assert name=='default4096_pair'
 result=[]
 for setting in ('measurement_default4096','calibration_default4096'):
  b=load_setting(ROOT/'workloads/dsk/settings.json',setting);tokens=b['tokens']
  result.append(dict(tokens=tokens,lengths=b['lengths'].tolist(),document_ids=b['document_ids'],
   sha256=hashlib.sha256(tokens.astype('<i4').tobytes()).hexdigest(),setting=setting))
 assert [sum(b['lengths']) for b in result]==[3896,3947]
 return result
def stage_bound(model,packs,stage,rank,width):
 total=sum(sum(b['lengths']) for b in packs)
 rows=sum(max(0,min(sum(b['lengths'])-rank*((sum(b['lengths'])+width-1)//width),(sum(b['lengths'])+width-1)//width)) for b in packs)
 boundary=rows*model.c['hc_mult']*model.c['width']*4*2
 return sum(p.numel()*32 for p in model.parameters())+(2 if stage==0 else 1)*4*1024**3+boundary*64+(32*total*model.c['vocab_size'] if stage==1 else 0)


def load_settings(names,max_tokens):
 result=[]
 for name in names:
  b=load_setting(ROOT/'workloads/dsk/settings.json',name)
  tokens=b['tokens'];lengths=b['lengths'].tolist()
  assert sum(lengths)==len(tokens)<=max_tokens and all(n>0 for n in lengths)
  result.append(dict(tokens=tokens,lengths=lengths,document_ids=b['document_ids'],
   sha256=hashlib.sha256(tokens.astype('<i4').tobytes()).hexdigest(),setting=name))
 return result
