import torch
import torch.nn.functional as F

def trunc_gauss_log_loss(
        mean,
        std,
        label,
        residual_target = None,
        residual_weight = 0.2,
        std_penalty_weight = 0.03
    ):
    # implementation of the maximum likelihood loss function for truncated gaussian

    # initialise tensors for a & b, which are the boundaries of the truncated gaussian
    a = torch.zeros_like(mean)
    b = torch.ones_like(mean)
    sqrt2 = torch.sqrt(torch.mul(torch.ones_like(mean), 2))
    # clamp std for stability
    std = torch.clamp(std, min = 1e-4)
    p1 = torch.log(std)
    p2 = torch.mul(0.5, torch.square(torch.div(torch.sub(mean, label), std)))
    normalizer = torch.sub(
        torch.erf(torch.div(torch.sub(b, mean), torch.mul(std, sqrt2))),
        torch.erf(torch.div(torch.sub(a, mean), torch.mul(std, sqrt2)))
    )
    normalizer = torch.clamp(normalizer, min = 1e-8)
    p3 = torch.log(normalizer)
    
    nll = torch.mean(torch.add(torch.add(p3, p2), p1))
    std_penalty = std_penalty_weight * torch.mean(std)
    if residual_target is None:
        residual_target = torch.abs(torch.sub(mean.detach(), label.detach()))
    residual_target = torch.clamp(residual_target.detach() + 0.02, min = 0.01, max = 0.20)
    residual_loss = F.smooth_l1_loss(std, residual_target)
    return nll + std_penalty + residual_weight * residual_loss
    
