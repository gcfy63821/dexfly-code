"""Shared running moments without gathering full rollouts between devices."""

import torch
import torch.distributed as dist


@torch.no_grad()
def update_normalization(stats, values):
    if not dist.is_initialized() or dist.get_world_size() == 1:
        stats.update(values)
        return
    if not stats.training or (stats.until is not None and stats.count >= stats.until):
        return
    # Double precision protects small variance when the mean is large.
    x = values.double()
    count = torch.tensor(float(x.shape[0]), device=x.device, dtype=torch.float64)
    total = x.sum(0, keepdim=True)
    dist.all_reduce(count)
    dist.all_reduce(total)
    mean = total / count
    squared = (x - mean).square().sum(0, keepdim=True)
    dist.all_reduce(squared)
    variance = squared / count
    old_count = stats.count.double()
    rate = count / (old_count + count)
    delta = mean - stats._mean.double()
    new_mean = stats._mean.double() + rate * delta
    new_var = stats._var.double() + rate * (
        variance - stats._var.double() + delta * (mean - new_mean)
    )
    stats._mean.copy_(new_mean)
    stats._var.copy_(new_var.clamp_min(0))
    stats._std.copy_(stats._var.sqrt())
    stats.count.add_(count.long())


@torch.no_grad()
def normalize_advantages(values):
    count = torch.tensor(float(values.numel()), device=values.device, dtype=torch.float64)
    total = values.double().sum()
    dist.all_reduce(count)
    dist.all_reduce(total)
    mean = total / count
    squared = (values.double() - mean).square().sum()
    dist.all_reduce(squared)
    # Match torch.std's sample variance, as used by RSL-RL.
    std = (squared / (count - 1).clamp_min(1)).sqrt()
    return (values - mean.to(values.dtype)) / (std.to(values.dtype) + 1e-8)


@torch.no_grad()
def state_max_difference(model):
    values = torch.cat([v.detach().flatten().float() for v in model.state_dict().values()])
    source = values.clone()
    dist.broadcast(source, src=0)
    difference = (values - source).abs().max()
    dist.all_reduce(difference, op=dist.ReduceOp.MAX)
    return float(difference)
