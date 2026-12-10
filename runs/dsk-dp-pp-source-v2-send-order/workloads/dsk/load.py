"""Load a frozen setting without rehashing the corpus. Only dependency: NumPy."""
import json
from pathlib import Path
import numpy as np

def load_setting(settings_path, name):
    settings = json.loads(Path(settings_path).read_text())
    matches = [r for r in settings['settings'] if r['name'] == name]
    if len(matches) != 1:
        raise KeyError(name)
    row = matches[0]
    with np.load(row['path'], allow_pickle=False) as data:
        offsets, source = data['offsets'], data['tokens']
        chunks = [source[offsets[i]:offsets[i+1]] for i in row['document_indices']]
        lengths = np.asarray([len(x) for x in chunks], dtype=np.int64)
        if lengths.tolist() != row['lengths']:
            raise ValueError('Document lengths differ from frozen setting')
        tokens = np.concatenate(chunks)
    return dict(tokens=tokens, lengths=lengths,
                offsets=np.r_[np.int64(0), np.cumsum(lengths)],
                document_ids=list(row['document_ids']), split=row['split'],
                selected_tokens_sha256=row['selected_tokens_sha256'])
