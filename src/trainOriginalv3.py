import time
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np

from configs.config import (
    EPOCHS_HEAD, EPOCHS_P2, EPOCHS_P3,
    LR_HEAD, LR_BACKBONE, LR_HEAD_FT, PATIENCE, VERSION
)


def mixup_data(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def run_epoch(model, loader, criterion, device, optimizer=None, train=True, desc='', mixup_alpha=0.0):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()

    pbar = tqdm(loader, desc=desc, leave=False, ncols=90)
    with ctx:
        for imgs, labels in pbar:
            imgs, labels = imgs.to(device), labels.to(device)
            if train:
                optimizer.zero_grad()
                if mixup_alpha > 0:
                    imgs, labels_a, labels_b, lam = mixup_data(imgs, labels, alpha=mixup_alpha)
                    outputs = model(imgs)
                    loss    = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
                    correct += (outputs.argmax(1) == labels_a).sum().item()
                else:
                    outputs = model(imgs)
                    loss    = criterion(outputs, labels)
                    correct += (outputs.argmax(1) == labels).sum().item()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
            else:
                outputs = model(imgs)
                loss    = criterion(outputs, labels)
                correct += (outputs.argmax(1) == labels).sum().item()

            total_loss += loss.item() * imgs.size(0)
            total      += imgs.size(0)
            pbar.set_postfix(loss=f'{loss.item():.3f}')

    return total_loss / total, correct / total

# def run_epoch(model, loader, criterion, device, optimizer=None, train=True, desc=''):
#     model.train() if train else model.eval()
#     total_loss, correct, total = 0.0, 0, 0
#     ctx = torch.enable_grad() if train else torch.no_grad()

#     pbar = tqdm(loader, desc=desc, leave=False, ncols=90)
#     with ctx:
#         for imgs, labels in pbar:
#             imgs, labels = imgs.to(device), labels.to(device)
#             if train:
#                 optimizer.zero_grad()
#                 outputs = model(imgs)
#                 loss    = criterion(outputs, labels)
#                 correct += (outputs.argmax(1) == labels).sum().item()
#                 loss.backward()
#                 torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
#                 optimizer.step()
#             else:
#                 outputs = model(imgs)
#                 loss    = criterion(outputs, labels)
#                 correct += (outputs.argmax(1) == labels).sum().item()

#             total_loss += loss.item() * imgs.size(0)
#             total      += imgs.size(0)
#             pbar.set_postfix(loss=f'{loss.item():.3f}')

#     return total_loss / total, correct / total


def train_all_phases(model, train_loader, val_loader, criterion, device, save_path, version):
    history      = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0.0
    total_start  = time.time()

    # ── Phase 1: Head only ────────────────────────────────────────────────────
    print('=== PHASE 1: HEAD ONLY (backbone frozen) ===')
    model.freeze_backbone()

    optimizer_p1 = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR_HEAD, weight_decay=1e-3
    )
    scheduler_p1 = optim.lr_scheduler.OneCycleLR(
        optimizer_p1, max_lr=LR_HEAD,
        steps_per_epoch=len(train_loader),
        epochs=EPOCHS_HEAD, pct_start=0.2, anneal_strategy='cos'
    )

    for epoch in range(1, EPOCHS_HEAD + 1):
        t0 = time.time()
        t_loss, t_acc = run_epoch(model, train_loader, criterion, device, optimizer_p1, train=True,  desc=f'P1 E{epoch:02d} Train', mixup_alpha=0.0)
        v_loss, v_acc = run_epoch(model, val_loader,   criterion, device, train=False, desc=f'P1 E{epoch:02d} Val')
        scheduler_p1.step()

        history['train_loss'].append(t_loss); history['train_acc'].append(t_acc)
        history['val_loss'].append(v_loss);   history['val_acc'].append(v_acc)

        tag = ''
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            torch.save(model.state_dict(), save_path / f'best_model_{version}.pth')
            tag = ' <- best'

        print(f'[Phase1] Epoch [{epoch:02d}/{EPOCHS_HEAD}] Train Loss: {t_loss:.4f} Acc: {t_acc:.4f} | Val Loss: {v_loss:.4f} Acc: {v_acc:.4f} | Time: {time.time()-t0:.1f}s{tag}')

    print(f'Phase 1 done. Best val acc: {best_val_acc:.4f}')

    # ── Phase 2: Partial unfreeze ─────────────────────────────────────────────
    print('=== PHASE 2: PARTIAL UNFREEZE (last 2 stages) ===')
    model.load_state_dict(torch.load(save_path /  f'best_model_{version}.pth', map_location=device))
    model.unfreeze_backbone(unfreeze_last_n_stages=2)

    trainable_p2 = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable params P2: {trainable_p2:,}')

    optimizer_p2 = optim.AdamW([
        {'params': [p for p in model.backbone.parameters() if p.requires_grad], 'lr': LR_BACKBONE * 2},
        {'params': model.head.parameters(), 'lr': LR_HEAD_FT}
    ], weight_decay=5e-4)
    scheduler_p2 = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer_p2, T_0=10, T_mult=1, eta_min=1e-7)

    no_improve = 0
    for epoch in range(1, EPOCHS_P2 + 1):
        t0 = time.time()
        t_loss, t_acc = run_epoch(model, train_loader, criterion, device, optimizer_p2, train=True,  desc=f'P2 E{epoch:02d} Train',  mixup_alpha=0.1)
        v_loss, v_acc = run_epoch(model, val_loader,   criterion, device, train=False, desc=f'P2 E{epoch:02d} Val')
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

        cur_bb_lr = optimizer_p2.param_groups[0]['lr']
        print(f'[Phase2] Epoch [{epoch:02d}/{EPOCHS_P2}] Train Loss: {t_loss:.4f} Acc: {t_acc:.4f} | Val Loss: {v_loss:.4f} Acc: {v_acc:.4f} | BB_LR: {cur_bb_lr:.2e} | Time: {time.time()-t0:.1f}s{tag}')

        if no_improve >= PATIENCE:
            print(f'Early stopping at epoch {epoch}')
            break

    print(f'Phase 2 done. Best val acc: {best_val_acc:.4f}')

    # ── Phase 3: Full unfreeze ────────────────────────────────────────────────
    print('=== PHASE 3: FULL UNFREEZE (low LR) ===')
    model.load_state_dict(torch.load(save_path /  f'best_model_{version}.pth', map_location=device))
    model.unfreeze_all()

    optimizer_p3 = optim.AdamW([
        {'params': model.backbone.parameters(), 'lr': LR_BACKBONE},
        {'params': model.head.parameters(),     'lr': LR_BACKBONE * 3}
    ], weight_decay=5e-4)
    scheduler_p3 = optim.lr_scheduler.CosineAnnealingLR(optimizer_p3, T_max=EPOCHS_P3, eta_min=1e-8)

    no_improve = 0
    for epoch in range(1, EPOCHS_P3 + 1):
        t0 = time.time()
        t_loss, t_acc = run_epoch(model, train_loader, criterion, device, optimizer_p3, train=True,  desc=f'P3 E{epoch:02d} Train',  mixup_alpha=0.1)
        v_loss, v_acc = run_epoch(model, val_loader,   criterion, device, train=False, desc=f'P3 E{epoch:02d} Val')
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

        cur_bb_lr = optimizer_p3.param_groups[0]['lr']
        print(f'[Phase3] Epoch [{epoch:02d}/{EPOCHS_P3}] Train Loss: {t_loss:.4f} Acc: {t_acc:.4f} | Val Loss: {v_loss:.4f} Acc: {v_acc:.4f} | BB_LR: {cur_bb_lr:.2e} | Time: {time.time()-t0:.1f}s{tag}')

        if no_improve >= PATIENCE:
            print(f'Early stopping at epoch {epoch}')
            break

    total_time = time.time() - total_start
    print(f'Total training time: {total_time/60:.1f} min')
    print(f'Best val acc: {best_val_acc:.4f}')

    return history


if __name__ == '__main__':
    # Entry point — dipanggil langsung via `python src/train.py`
    # Tapi biasanya dipanggil dari notebook lewat fungsi train_all_phases()
    pass
