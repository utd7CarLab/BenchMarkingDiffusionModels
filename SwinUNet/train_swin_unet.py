
import os, json, random
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import albumentations as A
from albumentations.pytorch import ToTensorV2

import matplotlib.pyplot as plt
from tqdm import tqdm

try:
    import torchsummary
    HAS_TORCHSUMMARY = True
except Exception:
    HAS_TORCHSUMMARY = False

from minisettings import (
    CFG_PATH, PRETRAINED_FULL_CKPT, PRETRAINED_ENCODER_CKPT,
)
from build_model import build_swinunet

# -----------------------------
# Configuration
# -----------------------------
p_save_root = r"path/to/save/directory"
DEVICE      = "cuda:0" if torch.cuda.is_available() else "cpu"

# Training
LR                 = 1e-4
BATCH_SIZE         = 4
NUM_EPOCHS         = 200
WEIGHT_DECAY       = 1e-5
SAVE_FREQ_EPOCH    = 5
PATIENCE           = 50
NUM_CLASSES        = 1
IMG_SIZE           = 224
THRESH             = 0.5  # fixed threshold

# Data
sig          = "SRF"
p_data_root  = os.path.join(r"path/to/folder/which/has/mapping/for/folds/for5CrossValidation", sig)
p_save_root  = os.path.join(p_save_root, sig)
os.makedirs(p_save_root, exist_ok=True)

# -----------------------------
# Losses & Metrics
# -----------------------------
def dice_loss(logits, targets, eps=1e-6):
    p = torch.sigmoid(logits)
    num = 2*(p*targets).sum(dim=(2,3)) + eps
    den = p.sum(dim=(2,3)) + targets.sum(dim=(2,3)) + eps
    return 1 - (num/den).mean()

def dice_from_binary(preds, targets, eps=1e-6):
    inter = (preds*targets).sum(dim=(1,2,3))
    union = preds.sum(dim=(1,2,3)) + targets.sum(dim=(1,2,3))
    return ((2*inter + eps) / (union + eps)).mean()

def dice_per_sample(preds, targets, eps=1e-6):
    inter = (preds*targets).sum(dim=(1,2,3))
    union = preds.sum(dim=(1,2,3)) + targets.sum(dim=(1,2,3))
    return ((2*inter + eps) / (union + eps))

# -----------------------------
# Dataset
# -----------------------------
class SegmentationDataset(Dataset):
    def __init__(self, data_list, transform=None):
        self.data_list = data_list
        self.transform = transform

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        item = self.data_list[idx]
        image_path = item['image']
        mask_path  = item['mask']

        # No PIL resizing here; Albumentations handles resize & normalization
        img  = (np.array(Image.open(image_path).convert('RGB').resize((224, 224))) / 255.0).astype(np.float32)
        mask = np.array(Image.open(mask_path).convert('L').resize((224, 224)))
        mask = (mask > 127).astype(np.uint8)  # binary {0,1}

        if self.transform:
            out = self.transform(image=img, mask=mask)
            img  = out['image']          # torch.FloatTensor [3,H,W] in [0,1]
            mask = out['mask']           # torch.Tensor [H,W]
        return img, mask, os.path.basename(image_path)

# Albumentations: resize + simple normalize (scale to [0,1], no mean/std shift)
train_transform = A.Compose([
    # A.Resize(IMG_SIZE, IMG_SIZE, interpolation=1),   # bilinear
    A.HorizontalFlip(p=0.5),
    # A.Normalize(),  # divides by 255 only
    ToTensorV2()
])
val_transform = A.Compose([
    # A.Resize(IMG_SIZE, IMG_SIZE, interpolation=1),
    # A.Normalize(),  # divides by 255 only
    ToTensorV2()
])

# -----------------------------
# Helpers for I/O & plotting
# -----------------------------
def ensure_dirs(base: str, fold: int):
    p_fold = os.path.join(base, f"fold_{fold}")
    subdirs = {
        "root": p_fold,
        "on_the_fly": os.path.join(p_fold, "on_the_fly_plot"),
        "orig": os.path.join(p_fold, "original_image"),
        "gt": os.path.join(p_fold, "groundtruth"),
        "raw": os.path.join(p_fold, "raw_prob"),
        "bin": os.path.join(p_fold, "binarized_mask_pred"),
        "final": os.path.join(p_fold, "final_plots"),
    }
    for p in subdirs.values():
        os.makedirs(p, exist_ok=True)
    return subdirs

def save_panel(image_np, gt_np, prob_np, bin_np, out_png, titles=None, suptitle=None):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    titles = titles or ["Image", "GT", "Prob", "Bin"]
    axes[0].imshow(np.clip(image_np, 0, 1), cmap="gray"); axes[0].set_title(titles[0]); axes[0].axis("off")
    axes[1].imshow(gt_np, cmap="gray", vmin=0, vmax=1); axes[1].set_title(titles[1]); axes[1].axis("off")
    axes[2].imshow(prob_np, cmap="gray", vmin=0, vmax=1); axes[2].set_title(titles[2]); axes[2].axis("off")
    axes[3].imshow(bin_np, cmap="gray", vmin=0, vmax=1); axes[3].set_title(titles[3]); axes[3].axis("off")
    if suptitle:
        fig.suptitle(suptitle)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)

def tensor_image_to_np(img_t: torch.Tensor) -> np.ndarray:
    # img_t: [3,H,W] already in [0,1]
    return img_t.clamp(0,1).permute(1,2,0).cpu().numpy()

def save_gray_png(arr_01: np.ndarray, path_png: str, use_cmap=False):
    plt.figure(figsize=(4,4))
    if use_cmap:
        plt.imshow(arr_01, vmin=0, vmax=1)
    else:
        plt.imshow(arr_01, cmap="gray", vmin=0, vmax=1)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path_png, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close()

# -----------------------------
# Training across folds
# -----------------------------
all_fold_dice = {}

for fold in range(1, 6):
    torch.backends.cudnn.benchmark = True

    # Model
    model = build_swinunet(
        cfg_path=CFG_PATH,
        num_classes=NUM_CLASSES,
        img_size=IMG_SIZE,
        pretrained_full_ckpt=PRETRAINED_FULL_CKPT,
        pretrained_encoder_ckpt=PRETRAINED_ENCODER_CKPT,
        device=DEVICE
    ).to(DEVICE)

    if HAS_TORCHSUMMARY:
        try:
            torchsummary.summary(model, (3, IMG_SIZE, IMG_SIZE))
        except Exception:
            pass

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=8  # no verbose arg (deprecated)
    )

    # I/O
    dirs = ensure_dirs(p_save_root, fold)
    p_fold_root = dirs["root"]
    ckpt_best = os.path.join(p_fold_root, "best.pt")

    # load mapping
    mapping_file = os.path.join(p_data_root, f'fold_{fold}.json')
    with open(mapping_file, 'r') as f:
        data = json.load(f)
    train_data = data['train']
    val_data   = data['test']

    train_ds = SegmentationDataset(train_data, transform=train_transform)
    val_ds   = SegmentationDataset(val_data,   transform=val_transform)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)

    # --- Loss (no class weighting) ---
    criterion_bce = nn.BCEWithLogitsLoss()
    def combo_loss(logits, targets):
        return 0.5*criterion_bce(logits, targets) + 0.5*dice_loss(logits, targets)

    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(1, NUM_EPOCHS+1):
        # ------------------ Train ------------------
        model.train()
        running_train_loss = 0.0
        for imgs, masks, _ in tqdm(train_loader, desc=f"Fold{fold} Epoch{epoch} Train", leave=False):
            imgs  = imgs.to(DEVICE)  # [N,3,H,W] in [0,1]
            masks = masks.to(DEVICE).unsqueeze(1).float()  # [N,1,H,W]

            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs)  # [N,1,H,W]
            loss = combo_loss(logits, masks)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item() * imgs.size(0)

        avg_train_loss = running_train_loss / len(train_loader.dataset)
        print(f"[Fold {fold}] Epoch {epoch}/{NUM_EPOCHS} — Train Loss: {avg_train_loss:.4f}")

        # ------------------ Validation ------------------
        model.eval()
        running_val_loss = 0.0

        all_probs = []
        all_tgts  = []
        # reservoir sampling to pick one random sample for plotting
        seen = 0
        sel_img = sel_mask = sel_logit = sel_name = None

        with torch.no_grad():
            for (imgs, masks, names) in tqdm(val_loader, desc=f"Fold{fold} Epoch{epoch} Val", leave=False):
                imgs  = imgs.to(DEVICE).float()
                masks = masks.to(DEVICE).unsqueeze(1).float()

                logits = model(imgs)
                loss = combo_loss(logits, masks)
                running_val_loss += loss.item() * imgs.size(0)

                probs = torch.sigmoid(logits)

                all_probs.append(probs.detach().cpu())
                all_tgts.append(masks.detach().cpu())

                # pick one random sample from the whole val set
                for i in range(imgs.size(0)):
                    seen += 1
                    if random.random() < (1.0/seen):
                        sel_img   = imgs[i].detach().cpu()
                        sel_mask  = masks[i].detach().cpu()
                        sel_logit = logits[i].detach().cpu()
                        sel_name  = names[i]

        all_probs = torch.cat(all_probs, dim=0)  # [M,1,H,W]
        all_tgts  = torch.cat(all_tgts,  dim=0)  # [M,1,H,W]

        # Dice @ fixed threshold 0.5
        preds_all = (all_probs > THRESH).float()
        dice_050  = dice_from_binary(preds_all, all_tgts).item()

        avg_val_loss = running_val_loss / len(val_loader.dataset)
        scheduler.step(avg_val_loss)

        print(f"[Fold {fold}]              Val Loss: {avg_val_loss:.4f} | Dice@0.50={dice_050:.4f}")

        # Save best checkpoint (by loss)
        if avg_val_loss < best_val_loss - 1e-6:
            best_val_loss = avg_val_loss
            torch.save({"model": model.state_dict(),
                        "epoch": epoch}, ckpt_best)
            patience_counter = 0
        else:
            patience_counter += 1

        # ---- On-the-fly plot: one RANDOM image per epoch ----
        if sel_img is not None:
            img_np  = tensor_image_to_np(sel_img)                 # [H,W,3] in [0,1]
            gt_np   = sel_mask[0].numpy()
            prob_np = torch.sigmoid(sel_logit[0]).numpy()
            bin_np  = (prob_np > THRESH).astype(np.uint8)

            onfly_name = f"{Path(sel_name).stem}_e{epoch:04d}.png"
            onfly_path = os.path.join(dirs["on_the_fly"], onfly_name)
            save_panel(
                image_np=img_np,
                gt_np=gt_np,
                prob_np=prob_np,
                bin_np=bin_np,
                out_png=onfly_path,
                titles=["Image", "GT", "Prob", f"Bin@{THRESH:.2f}"],
                suptitle=f"Fold {fold} — Epoch {epoch} — Dice@0.50 {dice_050:.4f}"
            )

        if patience_counter >= PATIENCE:
            print(f"[Fold {fold}] Early stopping at epoch {epoch} (patience {PATIENCE})")
            break

        if (epoch % SAVE_FREQ_EPOCH) == 0:
            torch.save({"model": model.state_dict(), "epoch": epoch},
                       os.path.join(p_fold_root, f"epoch_{epoch}.pt"))

    # ------------------ Post-fold evaluation & artifact saving ------------------
    print(f"[Fold {fold}] Final evaluation & artifact saving...")
    ckpt = torch.load(ckpt_best, map_location=DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()

    all_probs = []
    all_tgts  = []
    all_names = []
    all_imgs  = []

    with torch.no_grad():
        for imgs, masks, names in DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False):
            imgs  = imgs.to(DEVICE).float()
            masks = masks.to(DEVICE).unsqueeze(1).float()
            logits = model(imgs)
            probs  = torch.sigmoid(logits)

            all_probs.append(probs.cpu())
            all_tgts.append(masks.cpu())
            all_imgs.append(imgs.cpu())
            all_names.extend(list(names))

    all_probs = torch.cat(all_probs, dim=0)   # [M,1,H,W]
    all_tgts  = torch.cat(all_tgts,  dim=0)   # [M,1,H,W]
    all_imgs  = torch.cat(all_imgs,  dim=0)   # [M,3,H,W]

    preds = (all_probs > THRESH).float()
    per_image_dice = dice_per_sample(preds, all_tgts).numpy()

    for i in range(all_probs.shape[0]):
        name_stem = Path(all_names[i]).stem
        img_np  = tensor_image_to_np(all_imgs[i])                 # [H,W,3]
        gt_np   = all_tgts[i,0].numpy()
        prob_np = all_probs[i,0].numpy()
        bin_np  = preds[i,0].numpy()

        # Save components
        Image.fromarray((np.clip(img_np,0,1)*255).astype(np.uint8)).save(os.path.join(dirs["orig"], f"{name_stem}.png"))
        save_gray_png(gt_np,   os.path.join(dirs["gt"],   f"{name_stem}.png"))
        save_gray_png(prob_np, os.path.join(dirs["raw"],  f"{name_stem}.png"), use_cmap=True)
        save_gray_png(bin_np,  os.path.join(dirs["bin"],  f"{name_stem}.png"))

        # Final panel with Dice in filename
        dice_i = float(per_image_dice[i])
        panel_name = f"{name_stem}__dice_{dice_i:.4f}.png"
        panel_path = os.path.join(dirs["final"], panel_name)
        save_panel(
            image_np=img_np,
            gt_np=gt_np,
            prob_np=prob_np,
            bin_np=bin_np,
            out_png=panel_path,
            titles=["Image", "GT", "Prob", f"Bin@{THRESH:.2f}"],
            suptitle=f"Fold {fold} — Dice {dice_i:.4f}"
        )

    # Record fold-level Dice (mean across val set at fixed thr)
    fold_mean_dice = float(per_image_dice.mean())
    all_fold_dice[str(fold)] = fold_mean_dice
    print(f"[Fold {fold}] Mean Dice@0.50: {fold_mean_dice:.4f}")

# -----------------------------
# Save Dice summary across folds
# -----------------------------
dice_vals = list(all_fold_dice.values())
mean_dice = float(np.mean(dice_vals)) if len(dice_vals) > 0 else 0.0
std_dice  = float(np.std(dice_vals))  if len(dice_vals) > 0 else 0.0

summary = {
    "fold_dice": all_fold_dice,
    "mean": mean_dice,
    "std": std_dice
}
with open(os.path.join(p_save_root, "dice_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("=== Dice Summary ===")
print(json.dumps(summary, indent=2))
