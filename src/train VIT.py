import time
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from configs.config import (
    EPOCHS_HEAD, EPOCHS_P2, EPOCHS_P3,
    LR_HEAD, LR_BACKBONE, LR_HEAD_FT, PATIENCE
)


class LabelSmoothingCE(nn.Module):
    def __init__(self, smoothing=0.1, weight=None):
        super().__init__()
        self.smoothing = smoothing
        self.weight    = weight

    def forward(self, pred, target):
        n_cls = pred.size(1)
        smooth = self.smoothing / (n_cls - 1)
        with torch.no_grad():
            soft = torch.full_like(pred, smooth)
            soft.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        log_prob = torch.log_softmax(pred, dim=1)
        if self.weight is not None:
            w = self.weight.to(pred.device)[target]
            loss = -(soft * log_prob).sum(1) * w
            return loss.sum() / w.sum()
        return -(soft * log_prob).sum(1).mean()


def mixup_data(x, y, alpha=0.4):
    lam = torch.distributions.Beta(alpha, alpha).sample().item() if alpha > 0 else 1.0
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def mixup_criterion(criterion, pred, ya, yb, lam):
    return lam * criterion(pred, ya) + (1 - lam) * criterion(pred, yb)


def run_epoch(model, loader, criterion, device, optimizer=None,
              train=True, use_mixup=False, desc=''):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()

    pbar = tqdm(loader, desc=desc, leave=False, ncols=90)
    with ctx:
        for imgs, labels in pbar:
            imgs, labels = imgs.to(device), labels.to(device)

            if train:
                optimizer.zero_grad()
                if use_mixup:
                    imgs_m, ya, yb, lam = mixup_data(imgs, labels)
                    outputs = model(imgs_m)
                    loss    = mixup_criterion(criterion, outputs, ya, yb, lam)
                    preds   = outputs.argmax(1)
                    correct += (lam * (preds == ya).float() + (1 - lam) * (preds == yb).float()).sum().item()
                else:
                    outputs = model(imgs)
                    loss    = criterion(outputs, labels)
                    correct += (outputs.argmax(1) == labels).sum().item()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            else:
                outputs = model(imgs)
                loss    = criterion(outputs, labels)
                correct += (outputs.argmax(1) == labels).sum().item()

            total_loss += loss.item() * imgs.size(0)
            total      += imgs.size(0)
            pbar.set_postfix(loss=f'{loss.item():.3f}')

    return total_loss / total, correct / total


def tta_predict(model, loader, device, n_aug=4):
    model.eval()
    all_probs = []
    with torch.no_grad():
        for _ in range(n_aug):
            probs_run = []
            for imgs, _ in loader:
                imgs = imgs.to(device)
                out  = torch.softmax(model(imgs), dim=1)
                probs_run.append(out.cpu())
            all_probs.append(torch.cat(probs_run))
    return torch.stack(all_probs).mean(0)


def train_all_phases(model, train_loader, val_loader, criterion, device, save_path, version):
    history      = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0.0
    total_start  = time.time()

    # Phase 1 — head only
    print('=== PHASE 1: HEAD ONLY ===')
    model.freeze_backbone()

    optimizer_p1 = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR_HEAD, weight_decay=1e-3
    )
    scheduler_p1 = optim.lr_scheduler.OneCycleLR(
        optimizer_p1, max_lr=LR_HEAD,
        steps_per_epoch=len(train_loader),
        epochs=EPOCHS_HEAD, pct_start=0.3, anneal_strategy='cos'
    )

    for epoch in range(1, EPOCHS_HEAD + 1):
        t0 = time.time()
        t_loss, t_acc = run_epoch(model, train_loader, criterion, device, optimizer_p1,
                                  train=True, use_mixup=False, desc=f'P1 E{epoch:02d} Train')
        v_loss, v_acc = run_epoch(model, val_loader, criterion, device,
                                  train=False, desc=f'P1 E{epoch:02d} Val')
        scheduler_p1.step()

        history['train_loss'].append(t_loss); history['train_acc'].append(t_acc)
        history['val_loss'].append(v_loss);   history['val_acc'].append(v_acc)

        tag = ''
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            torch.save(model.state_dict(), save_path / f'best_model_{version}.pth')
            tag = ' <- best'
        print(f'[P1] Ep {epoch:02d}/{EPOCHS_HEAD}  TL:{t_loss:.4f} TA:{t_acc:.4f}  VL:{v_loss:.4f} VA:{v_acc:.4f}  {time.time()-t0:.1f}s{tag}')

    print(f'Phase 1 done. Best val acc: {best_val_acc:.4f}')

    # Phase 2 — partial unfreeze + mixup
    print('=== PHASE 2: PARTIAL UNFREEZE + MIXUP ===')
    model.load_state_dict(torch.load(save_path / f'best_model_{version}.pth', map_location=device))
    model.unfreeze_backbone(unfreeze_last_n_stages=2)

    optimizer_p2 = optim.AdamW([
        {'params': [p for p in model.backbone.parameters() if p.requires_grad], 'lr': LR_BACKBONE * 3},
        {'params': model.head.parameters(), 'lr': LR_HEAD_FT}
    ], weight_decay=5e-4)
    scheduler_p2 = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer_p2, T_0=12, T_mult=1, eta_min=1e-7)

    no_improve = 0
    for epoch in range(1, EPOCHS_P2 + 1):
        t0 = time.time()
        t_loss, t_acc = run_epoch(model, train_loader, criterion, device, optimizer_p2,
                                  train=True, use_mixup=True, desc=f'P2 E{epoch:02d} Train')
        v_loss, v_acc = run_epoch(model, val_loader, criterion, device,
                                  train=False, desc=f'P2 E{epoch:02d} Val')
        scheduler_p2.step()

        history['train_loss'].append(t_loss); history['train_acc'].append(t_acc)
        history['val_loss'].append(v_loss);   history['val_acc'].append(v_acc)

        tag = ''
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            torch.save(model.state_dict(), save_path / f'best_model_{version}.pth')
            tag = ' <- best'
            no_improve = 0
        else:
            no_improve += 1

        bb_lr = optimizer_p2.param_groups[0]['lr']
        print(f'[P2] Ep {epoch:02d}/{EPOCHS_P2}  TL:{t_loss:.4f} TA:{t_acc:.4f}  VL:{v_loss:.4f} VA:{v_acc:.4f}  BB_LR:{bb_lr:.2e}  {time.time()-t0:.1f}s{tag}')

        if no_improve >= PATIENCE:
            print(f'Early stopping at epoch {epoch}')
            break

    print(f'Phase 2 done. Best val acc: {best_val_acc:.4f}')

    # Phase 3 — full unfreeze dengan layerwise LR
    print('=== PHASE 3: FULL UNFREEZE + LAYERWISE LR ===')
    model.load_state_dict(torch.load(save_path / f'best_model_{version}.pth', map_location=device))
    model.unfreeze_all()

    param_groups = model.get_layerwise_param_groups(
        base_lr=LR_BACKBONE, head_lr=LR_BACKBONE * 5, decay=0.75
    )
    optimizer_p3 = optim.AdamW(param_groups, weight_decay=5e-4)
    scheduler_p3 = optim.lr_scheduler.CosineAnnealingLR(optimizer_p3, T_max=EPOCHS_P3, eta_min=1e-8)

    no_improve = 0
    for epoch in range(1, EPOCHS_P3 + 1):
        t0 = time.time()
        t_loss, t_acc = run_epoch(model, train_loader, criterion, device, optimizer_p3,
                                  train=True, use_mixup=True, desc=f'P3 E{epoch:02d} Train')
        v_loss, v_acc = run_epoch(model, val_loader, criterion, device,
                                  train=False, desc=f'P3 E{epoch:02d} Val')
        scheduler_p3.step()

        history['train_loss'].append(t_loss); history['train_acc'].append(t_acc)
        history['val_loss'].append(v_loss);   history['val_acc'].append(v_acc)

        tag = ''
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            torch.save(model.state_dict(), save_path / f'best_model_{version}.pth')
            tag = ' <- best'
            no_improve = 0
        else:
            no_improve += 1

        bb_lr = optimizer_p3.param_groups[-2]['lr']
        print(f'[P3] Ep {epoch:02d}/{EPOCHS_P3}  TL:{t_loss:.4f} TA:{t_acc:.4f}  VL:{v_loss:.4f} VA:{v_acc:.4f}  BB_LR:{bb_lr:.2e}  {time.time()-t0:.1f}s{tag}')

        if no_improve >= PATIENCE:
            print(f'Early stopping at epoch {epoch}')
            break

    print(f'Total time: {(time.time()-total_start)/60:.1f} min | Best val acc: {best_val_acc:.4f}')
    return history


if __name__ == '__main__':
    pass