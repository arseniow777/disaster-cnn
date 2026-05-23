import torch
import torch.nn as nn
import timm


class DamageModelViT(nn.Module):
    def __init__(self, num_classes=2, dropout=0.3,
                 backbone='swin_base_patch4_window7_224'):
        super().__init__()
        self.backbone = timm.create_model(
            backbone, pretrained=True, num_classes=0,
            drop_path_rate=0.3
        )
        in_features = self.backbone.num_features

        self.head = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(dropout),
            nn.Linear(in_features, 512),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(512, num_classes),
        )

        self._backbone_name = backbone

    def _get_layer_groups(self):
        name = self._backbone_name
        if 'swin' in name:
            return [
                self.backbone.patch_embed,
                self.backbone.layers[0],
                self.backbone.layers[1],
                self.backbone.layers[2],
                self.backbone.layers[3],
                self.backbone.norm,
            ]
        else:
            blocks = list(self.backbone.blocks)
            mid    = len(blocks) // 2
            return [
                self.backbone.patch_embed,
                nn.Sequential(*blocks[:mid]),
                nn.Sequential(*blocks[mid:]),
                self.backbone.norm,
            ]

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self, unfreeze_last_n_stages=2):
        for p in self.backbone.parameters():
            p.requires_grad = False
        groups = self._get_layer_groups()
        for g in groups[-unfreeze_last_n_stages:]:
            for p in g.parameters():
                p.requires_grad = True

    def unfreeze_all(self):
        for p in self.backbone.parameters():
            p.requires_grad = True

    def get_layerwise_param_groups(self, base_lr, head_lr, decay=0.75):
        groups  = self._get_layer_groups()
        n       = len(groups)
        result  = []
        for i, g in enumerate(groups):
            lr = base_lr * (decay ** (n - 1 - i))
            result.append({'params': list(g.parameters()), 'lr': lr})
        result.append({'params': list(self.head.parameters()), 'lr': head_lr})
        return result

    def forward(self, x):
        return self.head(self.backbone(x))