"""Task-local stage launcher: GLOBAL-rank caches, bounded cache growth, no network overrides."""
import os,sys,time,json,runpy,threading
from pathlib import Path
rank=int(os.environ['RANK']);cache=Path(os.environ['BLT_COMPILE_CACHE'])/str(rank);cache.mkdir(parents=True,exist_ok=True)
os.environ['TORCHINDUCTOR_CACHE_DIR']=str(cache/'inductor');os.environ['TRITON_CACHE_DIR']=str(cache/'triton')
out=Path('runs')/f'blt-multinode-{os.environ["SLURM_JOB_ID"]}';out.mkdir(exist_ok=True)
def size():return sum(p.stat().st_size for p in cache.rglob('*') if p.is_file())
baseline=out/f'cache-baseline-rank{rank}.json'
if not baseline.exists():baseline.write_text(json.dumps(dict(bytes=size(),cache=str(cache),global_rank=rank,local_rank=int(os.environ['LOCAL_RANK']))))
start=json.loads(baseline.read_text())['bytes']
def monitor():
    while True:
        time.sleep(5)
        try:
            current=size()
            if current-start>60_000_000:
                (out/f'cache-limit-rank{rank}.txt').write_text(str(current-start));os._exit(74)
        except FileNotFoundError:pass
threading.Thread(target=monitor,daemon=True).start()
source=Path(os.environ['BLT_SNAPSHOT']);stage=sys.argv[1]
if stage=='validate':target=source/'scripts/check_blt_multinode.py';sys.argv=[str(target)]
elif stage=='profile':target=source/'scripts/profile_blt_research.py';sys.argv=[str(target),'--compile-local','--reuse-global-mapping']
elif stage=='train':
    p=Path('runs')/f'blt-batch-profile-{os.environ["SLURM_JOB_ID"]}';choices=json.loads((p/'recheck_ids.json').read_text())
    target=source/'scripts/train_blt_research.py';sys.argv=[str(target),'--candidate-ids',*choices,'--profile',str(p/'request.json'),'--plans',str(p/'plans'),'--packs','workloads/blt/manual_fixed4.json#measurement_2048','workloads/blt/manual_fixed4.json#measurement_4096','--warmup','2','--windows','3','--output',str(out/'training')]
else:raise ValueError(stage)
try:runpy.run_path(str(target),run_name='__main__')
finally:(out/f'cache-{stage}-rank{rank}.json').write_text(json.dumps(dict(bytes=size(),growth_bytes=size()-start,cache=str(cache))))
