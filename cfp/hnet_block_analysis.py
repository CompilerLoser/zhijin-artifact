"""Trusted whole-LM semantic adapter; infer common grouping identity."""
from dataclasses import replace
from cfp.hnet_analysis import Op,GRAPH,derive

def derive_blocks(selected_row_core=False):
 graph=(Op('embedding','pointwise','tokens',('document',)),
        Op('encoder','prefix_scan','embedding',('document',),'document','document'))
 graph+=tuple(replace(op,source='encoder') if op.source=='tokens' else op for op in GRAPH)
 graph+=(Op('decoder','prefix_scan','restored',('document',),'document','document'),
         Op('logits','pointwise','decoder',('document',)))
 proof=derive(graph)
 # Document ownership is legal only for keys surviving ALL reset-sensitive
 # accesses, including both outer recurrent blocks, not just the core.
 carried={'tokens':{'document'}}
 for op in graph:carried[op.name]=carried[op.source].intersection(op.preserves)
 blocks={'encoder':('embedding','encoder'),'core':('probability','selected','latent','ema','restored'),'decoder':('decoder','logits')}
 candidates={}
 for node,values in blocks.items():
  keys=set.intersection(*(carried[v] for v in values))
  keys.intersection_update(proof['grouping_keys'])
  candidates[node]=['replicated']+(['document'] if 'document' in keys else [])
 assert all('document' in v for v in candidates.values())
 if selected_row_core:candidates['core'].append('selected_row')
 proof.update(block_candidates=candidates,external_boundary='row bytes -> row logits',
  shared_conversion='entry byte replica feeds encoder and CE targets; owner/reset map reused by all blocks',
  obligations=proof['obligations']+['Mamba convolution and SSM are reset at complete document boundaries; no finite-halo approximation',
   'Each core auxiliary contribution uses global token normalization; replicated probability contribution divided by world',
   'Document->replica reverse sums all consumer adjoints; same-layout replicas reused without payload exchange'],
  scope='trusted H-Net three-block semantic adapter; identity propagation enables document strategy, runtime members not precomputed; internal core planner remains separate')
 if selected_row_core:
  proof['obligations']+=['selected_row core has document external layout; count vector builds original-order selected offsets using contiguous doc owner; explicit doc-row and row-doc paired conversions surround six row-query latent layers; no helper parameter SUM']
 return proof

