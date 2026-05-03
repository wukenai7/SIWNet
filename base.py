import torch
import torch.nn as nn
from torchvision import models


class MobileNetV3SmallBase(nn.Module):
    # MobileNetV3-Small backbone with a deeper scalar regression head.
    def __init__(self, weights=None):
        super().__init__()
        self.backbone = models.mobilenet_v3_small(weights=weights)
        self.feature_dim = self.backbone.classifier[0].in_features
        self.regressor = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.Hardswish(),
            nn.Dropout(p=0.2),
            nn.Linear(256, 64),
            nn.Hardswish(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.backbone.features(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        features = x.detach()
        prediction = self.regressor(x)
        return prediction, features


def create_base_net(pretrained=True) -> MobileNetV3SmallBase:
    # create the base network (feature backbone + point estimate head)
    weights = None
    if pretrained:
        try:
            weights = models.MobileNet_V3_Small_Weights.DEFAULT
        except AttributeError:
            weights = None
    return MobileNetV3SmallBase(weights=weights)
