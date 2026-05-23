import torch.nn as nn
import timm


class DamageModelVOriginal(nn.Module):
    def __init__(self, num_classes=3, dropout=0.5):
        super().__init__()
        self.backbone = timm.create_model('convnext_tiny', pretrained=True, num_classes=0, drop_path_rate=0.1)
        in_features   = self.backbone.num_features

        self.head = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(dropout),
            nn.Linear(in_features, 512),
            nn.GELU(),
            nn.LayerNorm(512),
            nn.Dropout(dropout * 0.5),
            nn.Linear(512, num_classes)
        )

        # self.head = nn.Sequential(
        #     nn.LayerNorm(in_features),
        #     nn.Dropout(0.4),
        #     nn.Linear(in_features, 256),
        #     nn.GELU(),
        #     nn.Dropout(0.2),
        #     nn.Linear(256, num_classes)
        # )

        # self.head = nn.Sequential(
        #     nn.LayerNorm(in_features),
        #     nn.Dropout(0.3),          # turun dari 0.4
        #     nn.Linear(in_features, 384),  # antara 256 dan 512
        #     nn.GELU(),
        #     nn.LayerNorm(384),        # tambah layernorm kedua — konsisten dengan ConvNeXt style
        #     nn.Dropout(0.15),         # turun dari 0.2
        #     nn.Linear(384, num_classes)
        # )

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self, unfreeze_last_n_stages=2):
        for p in self.backbone.parameters():
            p.requires_grad = False
        for stage in list(self.backbone.stages)[-unfreeze_last_n_stages:]:
            for p in stage.parameters():
                p.requires_grad = True
        for p in self.backbone.norm_pre.parameters():
            p.requires_grad = True

    def unfreeze_all(self):
        for p in self.backbone.parameters():
            p.requires_grad = True

    def forward(self, x):
        return self.head(self.backbone(x))


# import torch.nn as nn
# import timm


# class DamageModelVOriginal(nn.Module):
#     def __init__(self, num_classes=3, dropout=0.5):
#         super().__init__()
#         self.backbone = timm.create_model('convnext_tiny', pretrained=True, num_classes=0, drop_path_rate=0.1)
#         in_features   = self.backbone.num_features

#         self.head = nn.Sequential(
#             nn.LayerNorm(in_features),
#             nn.Dropout(0.4),
#             nn.Linear(in_features, 256),
#             nn.GELU(),
#             nn.Dropout(0.2),
#             nn.Linear(256, num_classes)
#         )

#     def freeze_backbone(self):
#         for p in self.backbone.parameters():
#             p.requires_grad = False

#     def unfreeze_backbone(self, unfreeze_last_n_stages=2):
#         for p in self.backbone.parameters():
#             p.requires_grad = False
#         for stage in list(self.backbone.stages)[-unfreeze_last_n_stages:]:
#             for p in stage.parameters():
#                 p.requires_grad = True
#         for p in self.backbone.norm_pre.parameters():
#             p.requires_grad = True

#     def unfreeze_all(self):
#         for p in self.backbone.parameters():
#             p.requires_grad = True

#     def get_layerwise_param_groups(self, base_lr, head_lr, decay=0.4):
#         stages = list(self.backbone.stages)
#         groups = []
#         n = len(stages)
#         for i, stage in enumerate(stages):
#             lr = base_lr * (decay ** (n - 1 - i))
#             groups.append({'params': list(stage.parameters()), 'lr': lr})
#         groups.append({'params': list(self.backbone.stem.parameters()),     'lr': base_lr * 0.05})
#         groups.append({'params': list(self.backbone.norm_pre.parameters()), 'lr': base_lr * 0.3})
#         groups.append({'params': list(self.head.parameters()),              'lr': head_lr})
#         return groups

#     def forward(self, x):
#         return self.head(self.backbone(x))