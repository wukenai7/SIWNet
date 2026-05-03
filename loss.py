import torch

def trunc_gauss_log_loss(mean, std, label):
    # implementation of the maximum likelihood loss function for truncated gaussian

    # initialise tensors for a & b, which are the boundaries of the truncated gaussian
    a = torch.zeros_like(mean)
    b = torch.ones_like(mean)
    sqrt2 = torch.sqrt(torch.mul(torch.ones_like(mean), 2))
    # clamp std for stability
    std = torch.clamp(std, min=1e-3, max=2.0)
    p1 = torch.log(std)
    p2 = 0.5 * torch.square((mean - label) / std)
    trunc_term = torch.erf((b - mean) / (std * sqrt2)) - torch.erf((a - mean) / (std * sqrt2))
    trunc_term = torch.clamp(trunc_term, min=1e-6)
    p3 = torch.log(trunc_term)

    return torch.mean(p1 + p2 + p3)
    
