"""Restore original parameter and Adam slices across FSDP world sizes on one host."""
import torch
import torch.distributed as dist


def restore(folder, old_world, model, optimizer, spec, step):
    old = [torch.load(folder/f'rank-{i}.pt', map_location='cpu', mmap=True, weights_only=True)
           for i in range(old_world)]
    for state in old:
        assert state['step'] == step
        assert all(state['spec'][k] == v for k,v in spec.items()
                   if k not in ('world_size','gradient_accumulation'))
    params = list(model.named_parameters())
    names = [name for name,_ in params]
    assert all(list(s['shards']) == names for s in old)
    widths = torch.tensor([p.numel() for _,p in params], device='cuda')
    parts = [torch.empty_like(widths) for _ in range(dist.get_world_size())]
    dist.all_gather(parts,widths)
    sizes = torch.stack(parts).cpu()
    starts = sizes[:dist.get_rank()].sum(0).tolist()
    totals = sizes.sum(0).tolist()
    old_ids = [s['optimizer']['param_groups'][0]['params'] for s in old]
    for j,(name,p) in enumerate(params):
        values = [s['shards'][name].reshape(-1) for s in old]
        assert sum(v.numel() for v in values) == totals[j], name
        if not p.numel():
            continue
        first,last = starts[j],starts[j]+p.numel()
        offset=0
        for i,v in enumerate(values):
            lo,hi=max(first,offset),min(last,offset+v.numel())
            if lo < hi:
                dst=slice(lo-first,hi-first)
                src=slice(lo-offset,hi-offset)
                with torch.no_grad():
                    p.view(-1)[dst].copy_(v[src])
                moments=old[i]['optimizer']['state'].get(old_ids[i][j],{})
                target=optimizer.state[p]
                for key,t in moments.items():
                    if key=='step':
                        target[key]=t.to(p.device)
                    else:
                        if key not in target:
                            target[key]=torch.zeros_like(p)
                        target[key].view(-1)[dst].copy_(t.reshape(-1)[src])
            offset+=v.numel()
    print(f'Restored weights and Adam shards at update {step} from {old_world} ranks',flush=True)
