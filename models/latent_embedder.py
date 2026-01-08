import torch
import torch.nn as nn
import timm

class LatentEmbedder(nn.Module):
    def __init__(self, backbone_name='resnet50', pretrained=True, freeze=False, out_dim=512):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, features_only=True, out_indices=[-1])
        with torch.no_grad():
            dummy = self.backbone(torch.randn(1, 3, 224, 224))
            feat_dim = dummy[0].shape[1]
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(feat_dim, out_dim)
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward(self, x):
        feat = self.backbone(x)[0]
        feat = self.pool(feat).flatten(1)
        return self.proj(feat)
