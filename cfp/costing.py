"""Sample access counts and conservative buffers for the implemented tiny graph.
Time is a calibrated additive approximation, not exact NCCL wire traffic or makespan.
"""
import math

def own(i,n,p):return min(i//max(1,math.ceil(n/p)),p-1)

def access(lengths,p,organization):
    n=sum(lengths); ends=[];reads=[];start=0
    for length in lengths:
        for e in range(3,length,4):
            ends.append(start+e)
            reads.append(set(range(start+max(0,e-7),start+e+1)))
        start+=length
    assignment=[own(e,n,p) if organization=='grouped' else own(i,len(ends),p) for i,e in enumerate(ends)]
    needed=[set() for _ in range(p)];pop=[0]*p
    for r,items in zip(assignment,reads):needed[r].update(items);pop[r]+=1
    send=[0]*p;recv=[0]*p
    for r,items in enumerate(needed):
        for s in items:
            q=own(s,n,p)
            if q!=r:recv[r]+=1;send[q]+=1
    conversion_send=[0]*p;conversion_recv=[0]*p
    for i,q in enumerate(assignment):
        t=own(i,len(ends),p)
        if q!=t:conversion_send[q]+=1;conversion_recv[t]+=1
    return dict(n=n,outputs=len(ends),population=pop,source_unique=[len(s) for s in needed],
        source_send=send,source_recv=recv,row_conversion_send=conversion_send,row_conversion_recv=conversion_recv)

def linear(profile,key,rows):
    a,b=profile[key];slope=max(0.,(b['ms']-a['ms'])/(b['rows']-a['rows']))
    return max(0.,a['ms']+slope*(rows-a['rows']))

def coefficients(samples,p,profile):
    costs={};details={}
    for g in ['flat','grouped']:
        stats=[access(l,p,g) for l in samples];details[g]=stats
        costs['g_'+g]=sum(linear(profile,'source',max(max(s['source_send']),max(s['source_recv'])))+linear(profile,'compute',max(s['population'])) for s in stats)/len(stats)
        costs['y_'+g+'_replicated']=sum(linear(profile,'replicated',s['outputs']) for s in stats)/len(stats)
        if g=='grouped':costs['y_grouped_row']=sum(linear(profile,'row',max(max(s['row_conversion_send']),max(s['row_conversion_recv']))) for s in stats)/len(stats)
    for b in range(2):
        for interface in ['row','replicated']:
            count=sum(sum(length//4 for length in l) for l in samples)/len(samples)
            costs[f'c{b}_{interface}']=linear(profile,'consumer',count if interface=='replicated' else math.ceil(count/p))
    return costs,details

def memory_coefficients(domain,p,width,dim):
    n=domain['max_tokens'];o=n//4
    # Saved tensors plus their adjoints and temporary overlap; conservative sum,
    # no average group population. Device/runtime reserve is explicit and separate.
    param=(2*width*2*dim+4*2*dim+dim)*4*5
    reserve=domain['runtime_reserve_bytes'];fixed=reserve+param+n*width*4
    group_buffer=n*width*4*3+n*2*dim*4*4+o*8*dim*4*5+o*8*8*4
    m={'g_flat':group_buffer,'g_grouped':group_buffer}
    for b in range(2):
        m[f'c{b}_row']=math.ceil(o/p)*dim*4*2
        m[f'c{b}_replicated']=o*dim*4*2
    m['y_flat_replicated']=o*dim*4*4+o*8*p
    m['y_grouped_replicated']=m['y_flat_replicated']
    m['y_grouped_row']=o*dim*4*4+o*8*4
    return fixed,m
