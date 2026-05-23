import torch.nn as nn
import timm

class DamageModelVOriginal3(nn.Module):
    def __init__(self, num_classes=3, dropout=0.5):
        super().__init__()
        self.backbone = timm.create_model('densenet121', pretrained=True, num_classes=0)
        in_features   = self.backbone.num_features  # 1024

        self.head = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Dropout(dropout),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout * 0.5),
            nn.Linear(512, num_classes)
        )

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self, unfreeze_last_n_stages=2):
        for p in self.backbone.parameters():
            p.requires_grad = False
        # DenseNet punya denseblock0-3
        all_blocks = [
            self.backbone.features.denseblock1,
            self.backbone.features.denseblock2,
            self.backbone.features.denseblock3,
            self.backbone.features.denseblock4,
        ]
        for block in all_blocks[-unfreeze_last_n_stages:]:
            for p in block.parameters():
                p.requires_grad = True
        for p in self.backbone.features.norm5.parameters():
            p.requires_grad = True

    def unfreeze_all(self):
        for p in self.backbone.parameters():
            p.requires_grad = True

    def forward(self, x):
        return self.head(self.backbone(x))