"""Small complete-document settings; CPU only, no corpus copies."""
import hashlib, json, importlib.util
from pathlib import Path
import numpy as np
ROOT=Path('/opt/cfp-workspace')
DATA=ROOT/'data/intro_motivation_20261027/processed/deepseek'
COST=ROOT/'src/cfp_next/experment/cfp/costing.py'
def sha(b): return hashlib.sha256(b).hexdigest()
def tokenhash(t): return sha(np.asarray(t,dtype='<i4').tobytes())
spec=importlib.util.spec_from_file_location('costing',COST); cost=importlib.util.module_from_spec(spec); spec.loader.exec_module(cost)
manifest=json.loads((DATA/'manifest.json').read_text())
result={'schema':1,'costing_sha256':sha(COST.read_bytes()),'prepare_sha256':sha(Path(__file__).read_bytes()),'manifest_sha256':sha((DATA/'manifest.json').read_bytes()),'settings':[],'splits':{}}
selected={}
for split in ('calibration','measurement'):
    path=DATA/(split+'.npz'); z=np.load(path); tokens=z['tokens']; offsets=z['offsets']; lengths=np.diff(offsets)
    ids=manifest['splits'][split]['article_ids']
    assert offsets[0]==0 and offsets[-1]==len(tokens) and len(ids)==len(lengths) and np.all(lengths>0)
    assert sha(path.read_bytes())==manifest['splits'][split]['sha256']
    assert all(tokens[int(b)-1]==manifest['eos_token_id'] for b in offsets[1:])
    result['splits'][split]={'documents':len(ids),'tokens':len(tokens),'length_min_max':[int(min(lengths)),int(max(lengths))],'npz_sha256':sha(path.read_bytes())}
    selected[split]={}
    def pack(name,budget,lo,hi,chosen=None):
        if chosen is None:
            chosen=[];total=0
            for i,n in enumerate(lengths):
                if lo<=n<=hi and total+int(n)<=budget: chosen.append(i); total+=int(n)
        ls=[int(lengths[i]) for i in chosen]
        hashes=[tokenhash(tokens[offsets[i]:offsets[i+1]]) for i in chosen]
        selected[split].update(zip((ids[i] for i in chosen),hashes))
        record={'name':split+'_'+name,'split':split,'path':str(path),'budget':budget,'filter_length_inclusive':[lo,hi],'selection':'original-order first-fit skip non-fitting whole documents' if not name.startswith('permutation') else 'controlled permutation of default16k','document_indices':chosen,'document_ids':[ids[i] for i in chosen],'lengths':ls,'document_token_sha256':hashes,'selected_tokens_sha256':tokenhash(np.concatenate([tokens[offsets[i]:offsets[i+1]] for i in chosen])),'tokens':sum(ls),'effective_kv':sum(n//4 for n in ls),'diagnostics':{str(p):{g:cost.access(ls,p,g) for g in ('flat','grouped')} for p in (2,4,8)}}
        result['settings'].append(record); return chosen
    for budget in (4096,8192,16384):
        chosen=pack('default'+str(budget),budget,4,budget)
    pack('controlled_short8192',8192,4,1024)
    pack('controlled_long8192',8192,2048,8192)
    for name,order in [('reverse',list(reversed(chosen))),('ascending',sorted(chosen,key=lambda i:int(lengths[i]))),('descending',sorted(chosen,key=lambda i:-int(lengths[i])))]:
        pack('permutation_'+name,16384,4,16384,order)
a,b=selected.values()
result['overlap']={'selected_unique_documents':{s:len(v) for s,v in selected.items()},'cross_split_shared_ids':sorted(set(a)&set(b)),'cross_split_shared_token_hashes':sorted(set(a.values())&set(b.values())),'within_split_duplicate_hashes':{s:len(v)-len(set(v.values())) for s,v in selected.items()},'scope':'selected complete token sequences only; not fuzzy text dedup; settings within each split intentionally overlap'}
Path(__file__).with_name('settings.json').write_text(json.dumps(result,indent=2)+'\n')
for r in result['settings']:
    d=r['diagnostics']['4'];print(r['name'],r['tokens'],r['effective_kv'],len(r['lengths']),{g:sum(d[g]['source_recv']) for g in d})
print(result['overlap'])
