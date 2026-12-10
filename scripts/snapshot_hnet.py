"""Pre-submit small owned-source snapshot; never archives environments/data."""
import sys,hashlib,json,shutil
from pathlib import Path
root=Path(__file__).resolve().parents[1];out=root/'runs/hnet-versions'/sys.argv[1]
out.mkdir(parents=True,exist_ok=False)
files=sorted(set(root.glob('models/hnet*.py'))|set(root.glob('cfp/hnet*.py'))|set(root.glob('scripts/*hnet*.py'))|set(root.glob('scripts/*hnet*.sbatch'))|set(root.glob('workloads/hnet/*.py'))|set(root.glob('workloads/hnet/*.json')))
manifest={}
for p in files:
 relative=p.relative_to(root);dst=out/relative;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst);manifest[str(relative)]=hashlib.sha256(p.read_bytes()).hexdigest()
(out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(out)
