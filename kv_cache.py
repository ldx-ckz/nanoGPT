import torch


class LayerCache(list):
    def __init__(self, capacity, absorb):
        super().__init__()
        self.capacity = capacity
        self.absorb = absorb
        self.buffers = []


def append_kv(past, slot, tensor, offset):
    if not isinstance(past, LayerCache):
        return tensor if past is None else torch.cat((past[slot], tensor), dim=-2)
    end = offset + tensor.size(-2)
    if end > past.capacity:
        raise ValueError("KV cache capacity exceeded")
    if slot == len(past):
        past.buffers.append(tensor.new_empty(*tensor.shape[:-2], past.capacity, tensor.size(-1)))
        past.append(None)
    buffer = past.buffers[slot]
    if buffer.shape[:-2] != tensor.shape[:-2] or buffer.dtype != tensor.dtype:
        raise ValueError("Cache batch and precision must stay fixed")
    buffer[..., offset:end, :].copy_(tensor)
    past[slot] = buffer[..., :end, :]
    return past[slot]


def stable_topk(scores, k):
    cutoff = scores.topk(k, dim=-1).values[..., -1:]
    above = scores > cutoff
    tied = scores == cutoff
    remaining = k - above.sum(-1, keepdim=True)
    selected = above | (tied & (tied.cumsum(-1) <= remaining))
    return selected.int().topk(k, dim=-1, sorted=False).indices
