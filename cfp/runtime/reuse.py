"""Apply one existing request map to fresh values; caller owns its lifetime."""
import torch.distributed as dist

def apply_existing_transfer(source,record):
    """Fresh values using one invocation's immutable contiguous-row request map."""
    r=record
    assert len(source)==r.source_rows and source.element_size()==r.value_element_size
    values=source.new_empty((sum(r.send_counts),source.shape[1]))
    responses=source[r.incoming_ids-r.source_lo].contiguous()
    dist.all_to_all_single(values,responses,r.send_counts,r.recv_counts,group=getattr(r,'group',None))
    result=source.new_empty((len(r.unique_ids),source.shape[1]))
    result[r.local_mask]=source[r.unique_ids[r.local_mask]-r.source_lo]
    result[r.request_order]=values
    return result.detach().requires_grad_(True)
