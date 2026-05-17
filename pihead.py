import torch
import torch.nn as nn
from torch import Tensor

class PIHead(nn.Module):
    # implementation of the prediction interval head
    def __init__(self, input_size, min_std = 0.01, max_std = 0.20):
        super().__init__()
        self.min_std = min_std
        self.max_std = max_std
        self.register_buffer("std_scale", torch.ones(1))
        # create the prediction interval head layers
        self.net = nn.Sequential(
                nn.LayerNorm(input_size),
                nn.Linear(input_size, 256),
                nn.SiLU(),
                nn.Linear(256, 128),
                nn.SiLU(),
                nn.Linear(128, 1)
                )
        nn.init.constant_(self.net[-1].bias, -2.5)
    
    def forward(self, x):
        raw_std = self.net(x)
        std = self.min_std + (self.max_std - self.min_std) * torch.sigmoid(raw_std)
        return torch.clamp(std * self.std_scale, min = self.min_std, max = self.max_std)
