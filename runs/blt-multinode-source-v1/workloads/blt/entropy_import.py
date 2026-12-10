"""Per-document fixed-threshold BLT entropy import (published-trace policy only)."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

OFFICIAL_REVISION = 'bbc205c2b7feae2b66c3c76912432002285db559'

def convert_document(document):
    raw = np.asarray(document['tokens'])
    if raw.ndim != 1 or raw.dtype.kind not in 'iu':
        raise ValueError('tokens must be a one-dimensional integer list')
    tokens = raw.astype(np.int64)
    n = len(tokens)
    if n < 2 or tokens[0] != 1 or tokens[-1] != 2 or not np.all((tokens[1:-1] >= 4) & (tokens[1:-1] <= 259)):
        raise ValueError('one complete document: BOS=1, byte+4 interior, EOS=2')
    entropy = np.asarray(document['entropy'], dtype=np.float64)
    threshold = float(document['threshold'])
    if entropy.shape != (n,) or not np.isfinite(entropy).all() or not np.isfinite(threshold):
        raise ValueError('one finite next-token entropy per input position and finite threshold required')
    digest = hashlib.sha256(tokens.astype('<i4').tobytes()).hexdigest()
    if document.get('token_sha256', digest) != digest:
        raise ValueError('token_sha256 mismatch (little-endian int32 token IDs)')
    # Same as official find_entropy_patch_start_ids(include_next_token=True):
    # entropy[i] predicts position i+1. BOS patch is forced to length one.
    starts = np.r_[0, 1, np.flatnonzero(entropy[1:] > threshold) + 2]
    lengths = np.diff(np.r_[starts, n + 1])
    enc = np.searchsorted(np.cumsum(lengths), np.arange(n), side='right')
    dec = np.searchsorted(np.cumsum(lengths[1:]), np.arange(n), side='right')
    assert lengths[0] == 1 and np.all(lengths > 0) and lengths.sum() == n + 1
    assert np.all(np.cumsum(lengths)[dec] - 1 <= np.arange(n))
    return dict(tokens=tokens.tolist(), token_sha256=digest, entropy=entropy.tolist(),
                entropy_source=document.get('entropy_source', 'unknown'),
                model_revision=document.get('model_revision', 'unknown'), threshold=threshold,
                patch_lengths=lengths.tolist(), patch_start_positions=starts.tolist(),
                token_positions=list(range(n)), encoder_patch_ids=enc.tolist(), decoder_patch_ids=dec.tolist(),
                scope=document.get('scope', 'User-supplied offline entropy; provenance not independently verified'))

def convert_pack(data):
    documents = [convert_document(d) for d in data['documents']]
    if not documents:
        raise ValueError('at least one complete document required')
    lengths = [len(d['tokens']) for d in documents]
    return dict(kind='offline-entropy-threshold', official_helper_revision=OFFICIAL_REVISION,
                split=data.get('split', 'unspecified'), scope=data.get('scope', 'No split-disjointness or checkpoint validation implied'),
                lengths=lengths, offsets=np.r_[0, np.cumsum(lengths)].tolist(), documents=documents)

def load_entropy_pack(path):
    """Read input or converted JSON; return existing research loader keys.

    Both forms are re-derived from entropy, so edited cached metadata cannot silently
    change runtime membership. Conversion is CPU work, outside a GPU kernel.
    """
    pack = convert_pack(json.loads(Path(path).read_text()))
    docs = pack['documents']
    return dict(kind=pack['kind'], tokens=np.asarray([t for d in docs for t in d['tokens']], dtype=np.int64),
                lengths=pack['lengths'], offsets=np.asarray(pack['offsets'], dtype=np.int64),
                patches=[d['patch_lengths'] for d in docs], documents=docs,
                document_token_sha256=[d['token_sha256'] for d in docs],
                repeated_document=len({d['token_sha256'] for d in docs}) < len(docs),
                split=pack['split'], scope=pack['scope'])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input'); parser.add_argument('output')
    args = parser.parse_args()
    pack = convert_pack(json.loads(Path(args.input).read_text()))
    Path(args.output).write_text(json.dumps(pack, indent=2) + '\n')
    print(json.dumps(dict(documents=len(pack['documents']), tokens=sum(pack['lengths']),
                          patches=sum(len(d['patch_lengths']) for d in pack['documents']), split=pack['split'])))

if __name__ == '__main__':
    main()
