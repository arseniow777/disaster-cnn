import torch.nn as nn
import timm

class DamageModelVOriginal4(nn.Module):
    def __init__(self, num_classes=3, dropout=0.5):
        super().__init__()
        self.backbone = timm.create_model('efficientnet_b3', pretrained=True, num_classes=0)
        in_features   = self.backbone.num_features  # 1536

        self.head = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(dropout),
            nn.Linear(in_features, 512),
            nn.GELU(),
            nn.LayerNorm(512),
            nn.Dropout(dropout * 0.5),
            nn.Linear(512, num_classes)
        )

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self, unfreeze_last_n_stages=2):
        for p in self.backbone.parameters():
            p.requires_grad = False
        # EfficientNet punya blocks[0]-blocks[6]
        all_blocks = list(self.backbone.blocks)
        for block in all_blocks[-unfreeze_last_n_stages:]:
            for p in block.parameters():
                p.requires_grad = True
        for p in self.backbone.conv_head.parameters():
            p.requires_grad = True

    def unfreeze_all(self):
        for p in self.backbone.parameters():
            p.requires_grad = True

    def forward(self, x):
        return self.head(self.backbone(x))