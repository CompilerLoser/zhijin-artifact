"""CPU comparison with pinned official helpers and published loader, no model inference."""
import argparse
import ast
import json
from pathlib import Path
import numpy as np
import torch
from workloads.blt.published import load_published, load_published_pack
from workloads.blt.entropy_import import convert_pack, load_entropy_pack

def main():
    p = argparse.ArgumentParser(); p.add_argument('--materials', default='materials/blt')
    p.add_argument('--output-dir', default='workloads/blt/entropy_example'); args = p.parse_args()
    root = Path(args.materials); out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    trace = load_published(root)
    ns = {'torch': torch}
    for file, names in [('data/patcher.py', {'patch_start_ids_from_patch_start_mask', 'check_non_zero_after_zero', 'patch_lengths_from_start_ids', 'find_entropy_patch_start_ids'}),
                        ('model/blt.py', {'patch_ids_from_lengths', 'decoder_patch_ids_from_lengths'})]:
        path = root / 'bytelatent' / file
        nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in names]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), ns)
    doc = dict(tokens=trace['tokens'].tolist(), entropy=trace['entropy'].tolist(), threshold=trace['threshold'],
               token_sha256=trace['token_sha256'], entropy_source='official published fixtures/tokens_with_entropies.json at ' + trace['provenance']['commit'],
               model_revision='unknown', scope=trace['scope'])
    results = []
    for copies in (1, 2):
        data = dict(split='semantic-fixture', scope='Repeated complete published trace; not independent measurement samples or locally inferred entropy', documents=[doc] * copies)
        path = out / f'input_{copies}doc.json'; path.write_text(json.dumps(data, indent=2) + '\n')
        pack = convert_pack(data); converted = out / f'metadata_{copies}doc.json'; converted.write_text(json.dumps(pack, indent=2) + '\n')
        loaded = load_entropy_pack(converted); old = load_published_pack(root, copies)
        assert np.array_equal(loaded['tokens'], old['tokens']) and loaded['patches'] == old['patches']
        assert loaded['lengths'] == old['lengths']
        for d in pack['documents']:
            n = len(d['tokens']); e = torch.tensor([d['entropy']], dtype=torch.float64)
            starts = ns['find_entropy_patch_start_ids'](e, threshold=d['threshold'], include_next_token=True)
            lens = ns['patch_lengths_from_start_ids'](starts, n + 1)
            assert lens[0].tolist() == d['patch_lengths']
            assert ns['patch_ids_from_lengths'](lens, n)[0].tolist() == d['encoder_patch_ids']
            assert ns['decoder_patch_ids_from_lengths'](lens, 0, n)[0].tolist() == d['decoder_patch_ids']
            assert d['token_positions'][0] == 0 and d['patch_start_positions'][:2] == [0, 1]
        results.append(dict(documents=copies, tokens=sum(loaded['lengths']), patches=sum(map(len, loaded['patches'])), offsets=loaded['offsets'].tolist(), official_helpers='PASS', published_loader='PASS'))
    (out / 'result.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results))

if __name__ == '__main__': main()
