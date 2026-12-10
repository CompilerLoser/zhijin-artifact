"""BLT-specific relation derivation from dynamic patch identity and shifted IDs.
No generic capture claim. Lists are replicated control metadata, not payload.
"""
import math


def own(i,n,p):return min(i//max(1,math.ceil(n/p)),p-1)


def derive(lengths,patches,window=None):
    enc=[];dec=[];doc_bytes=[];doc_patches=[];ends=[];bi=pi=0
    for length,pl in zip(lengths,patches):
        if not pl or pl[0]!=1 or min(pl)<1 or sum(pl)!=length+1:raise ValueError('dynamic patch contract')
        enc.extend([pi+j for j,k in enumerate(pl) for _ in range(k)][:length])
        dec.extend([pi+j for j,k in enumerate(pl[1:]) for _ in range(k)])
        doc_bytes.extend([len(doc_patches)]*length)
        doc_id=len(doc_patches);doc_patches.extend([doc_id]*len(pl))
        end=bi
        for k in pl:end+=k;ends.append(min(end-1,bi+length-1))
        bi+=length;pi+=len(pl)
    # doc labels above use previous patch total, stable and equal on both sides.
    def allowed(q,k):return q==k if window is None else k<=q<k+window
    er=[[j for j,k in enumerate(enc) if doc_bytes[j]==doc_patches[q] and allowed(q,k)] for q in range(pi)]
    pools=[[j for j,k in enumerate(enc) if k==q] for q in range(pi)]
    dr=[[k for k in range(pi) if doc_bytes[q]==doc_patches[k] and allowed(dec[q],k)] for q in range(bi)]
    return dict(tokens=bi,patches=pi,encoder=dict(reads=er,pool=pools,anchor=ends),decoder=dict(reads=dr,anchor=dec),
        relation='identity' if window is None else f'0 <= query_patch-source_patch < {window}',
        decoder_shift='drop first length; first patch=1; sum lengths=N+1',window=window)


def access(rel,side,organization,world):
    n=rel['tokens'];p=rel['patches'];qcount=p if side=='encoder' else n;scount=n if side=='encoder' else p
    r=rel[side];assignment=[own(r['anchor'][q],scount,world) if organization=='grouped' else own(q,qcount,world) for q in range(qcount)]
    needed=[set() for _ in range(world)];pop=[0]*world;regroup=exit_rows=0
    for q,dest in enumerate(assignment):
        pop[dest]+=1;needed[dest].update(r['reads'][q])
        if side=='encoder':needed[dest].update(r['pool'][q])
        elif own(q,qcount,world)!=dest:regroup+=1
        if own(q,qcount,world)!=dest:exit_rows+=1
    remote=[sum(own(i,scount,world)!=rank for i in rows) for rank,rows in enumerate(needed)]
    return dict(population=pop,source_remote_rows=remote,source_remote_total=sum(remote),query_regroup_rows=regroup,output_row_conversion_rows=exit_rows)
