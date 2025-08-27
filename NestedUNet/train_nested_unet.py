import torch
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms
from torch.utils.data import DataLoader, random_split, Dataset

from tqdm import tqdm
from torchvision.utils import make_grid
import numpy as np
import json
import os
from collections import defaultdict

import albumentations as A
from albumentations.pytorch import ToTensorV2

from losses import BCEDiceLoss, LovaszHingeLoss, BCE_MAE_MSE_Loss
from dataset_class import *
from architecture import NestedUNet

# ───────────────────────── helpers ───────────────────────── #

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p

def tensor_to_uint8_img(t):
    """
    t: CHW tensor or HxW tensor in [0,1] (best effort if scaled differently).
    Returns HxW or HxWx3 uint8 numpy (no colormap).
    """
    if isinstance(t, torch.Tensor):
        t = t.detach().cpu().float().numpy()
    # CHW -> HWC if needed
    if t.ndim == 3 and t.shape[0] in (1, 3):
        t = np.transpose(t, (1, 2, 0))
    # best-effort rescale to [0,1]
    t_min, t_max = float(np.min(t)), float(np.max(t))
    if t_max - t_min > 0:
        t = (t - t_min) / (t_max - t_min)
    t = np.clip(t * 255.0, 0, 255).astype(np.uint8)
    return t

def prob_to_uint8_gray(prob):
    """prob: HxW float in [0,1] (best effort)."""
    if isinstance(prob, torch.Tensor):
        prob = prob.detach().cpu().float().numpy()
    prob = np.clip(prob, 0.0, 1.0)
    return (prob * 255.0).astype(np.uint8)

def binarize_map(prob, thresh=0.5):
    if isinstance(prob, torch.Tensor):
        prob = prob.detach().cpu().float()
    return (prob > thresh).float()

def dice_coef(pred_bin, target_bin, eps=1e-7):
    """
    pred_bin, target_bin: tensors of shape [N,1,H,W] with values 0/1
    returns per-sample Dice (N,)
    """
    pred_bin = pred_bin.float()
    target_bin = target_bin.float()
    inter = (pred_bin * target_bin).sum(dim=(1, 2, 3))
    sums = pred_bin.sum(dim=(1, 2, 3)) + target_bin.sum(dim=(1, 2, 3))
    dice = (2.0 * inter + eps) / (sums + eps)
    return dice

def model_forward_sigmoid(net, x):
    out = net(x)
    if isinstance(out, (list, tuple)):
        out = out[-1]  # handle deep supervision
    return torch.sigmoid(out)

def make_2x2_plot_and_save(orig_rgb_np, gt_mask_np, raw_prob_np, bin_np, titles, save_path):
    """
    orig_rgb_np: HxWx3 uint8
    gt_mask_np:  HxW uint8 (0/255)
    raw_prob_np: HxW uint8 (0..255)
    bin_np:      HxW uint8 (0/255)
    titles: list of 4 strings for subplot titles
    """
    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    ax = axes.ravel()

    ax[0].imshow(orig_rgb_np)
    ax[0].set_title(titles[0])
    ax[0].axis('off')

    ax[1].imshow(gt_mask_np, cmap='gray')
    ax[1].set_title(titles[1])
    ax[1].axis('off')

    ax[2].imshow(raw_prob_np, cmap='gray')
    ax[2].set_title(titles[2])
    ax[2].axis('off')

    ax[3].imshow(bin_np, cmap='gray')
    ax[3].set_title(titles[3])
    ax[3].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close(fig)


class SegmentationDataset(Dataset):
    def __init__(self, data_list, transform=None):
        self.data_list = data_list
        self.transform = transform

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        image_path = self.data_list[idx]['image']
        mask_path = self.data_list[idx]['mask']

        image = np.array(Image.open(image_path).convert('RGB').resize((256, 256))) #  / 255.0
        mask = (np.array(Image.open(mask_path).convert('L').resize((256, 256))) > 127)*1.0

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        # return CHW image (ToTensorV2), mask (H,W) and filename
        return image, mask, os.path.basename(image_path)

train_transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.Normalize(),  # keep your current settings
    ToTensorV2()
])

val_transform = A.Compose([A.Normalize(), ToTensorV2()])

# ─── EDIT THESE ─────────────────────────────────────────────────────────────────

DEVICE = "cuda:1"
# model = model.to(DEVICE)
BATCH_SIZE = 4
LR = 1e-4
WEIGHT_DECAY = 1e-5
NUM_EPOCHS = 200
PATIENCE = 50
SAVE_FREQ_EPOCH = 5

sig = "IRF"

p_save_root = r"place/your/path"
ensure_dir(p_save_root)
p_data_root = os.path.join(r"path/to/folder/which/has/mapping/for/folds/for5CrossValidation", sig)
p_save_root = os.path.join(p_save_root, sig)
ensure_dir(p_save_root)

all_train_losses = []
all_val_losses = []

fold_stats = {}

for fold in range(1, 6):
    torch.backends.cudnn.benchmark = True
    criterion = BCEDiceLoss()
    model = NestedUNet(1, 3, deep_supervision=True)
    model = model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    print(f"\n=== Fold {fold} ===")
    p_save = os.path.join(p_save_root, f"fold_{fold}")
    ensure_dir(p_save)

    # subfolders requested
    p_otf = ensure_dir(os.path.join(p_save, "on_the_fly_plot"))
    p_raw = ensure_dir(os.path.join(p_save, "raw_prob"))
    p_bin = ensure_dir(os.path.join(p_save, "binarized_mask_pred"))
    p_ori = ensure_dir(os.path.join(p_save, "original_image"))
    p_gt  = ensure_dir(os.path.join(p_save, "groundtruth"))
    p_plots = ensure_dir(os.path.join(p_save, "plots"))

    mapping_file = os.path.join(p_data_root, f'fold_{fold}.json')
    with open(mapping_file, 'r') as f:
        data = json.load(f)
    train_data = data['train']
    val_data = data['test']

    # Build a basename -> fullpath mapping so we can reload originals for plotting/saving
    fname_to_imgpath = {os.path.basename(d['image']): d['image'] for d in (train_data + val_data)}
    fname_to_maskpath = {os.path.basename(d['image']): d['mask'] for d in (train_data + val_data)}

    train_ds = SegmentationDataset(train_data, transform=train_transform)
    val_ds = SegmentationDataset(val_data, transform=val_transform)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    # use deterministic order for val to simplify per-epoch preview selection
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # small one-sample loader for quick per-epoch on-the-fly plot
    val_preview_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
    preview_imgs, preview_masks, preview_names = next(iter(val_preview_loader))
    preview_name = preview_names[0]
    # cache the original RGB (resized) for the preview image to avoid transform inversion issues
    preview_orig = Image.open(fname_to_imgpath[preview_name]).convert('RGB').resize((256, 256))
    preview_orig_np = np.array(preview_orig)

    best_val_loss = float('inf')
    train_losses, val_losses = [], []

    # EARLY STOP: reset patience counter for this fold
    epochs_without_improvement = 0

    for epoch in range(1, NUM_EPOCHS+1):
        # Training
        model.train()
        running_train_loss = 0.0
        for imgs, masks, _ in tqdm(train_loader, desc=f"Fold{fold} Epoch{epoch} Train", leave=False):
            imgs = imgs.to(DEVICE).float()           # [B,C,H,W]
            masks = masks.to(DEVICE).unsqueeze(1).float()  # [B,1,H,W]

            optimizer.zero_grad()
            outputs = model_forward_sigmoid(model, imgs)   # [B,1,H,W]
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item() * imgs.size(0)

        avg_train_loss = running_train_loss / len(train_loader.dataset)
        train_losses.append(avg_train_loss)
        print(f"Epoch {epoch}/{NUM_EPOCHS} — Train Loss: {avg_train_loss:.4f}")

        # Validation
        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for imgs, masks, names in tqdm(val_loader, desc=f"Fold{fold} Epoch{epoch} Val", leave=False):
                imgs = imgs.to(DEVICE).float()
                masks = masks.to(DEVICE).unsqueeze(1).float()
                outputs = model_forward_sigmoid(model, imgs)  # [B,1,H,W]
                loss = criterion(outputs, masks)
                running_val_loss += loss.item() * imgs.size(0)

        avg_val_loss = running_val_loss / len(val_loader.dataset)
        val_losses.append(avg_val_loss)
        print(f" Val   Loss: {avg_val_loss:.4f}")

        # ── On-the-fly per-epoch plot (one image) ── #
        with torch.no_grad():
            img_prev = preview_imgs.to(DEVICE).float()
            out_prev = model_forward_sigmoid(model, img_prev)  # [1,1,H,W]
            prob_prev = out_prev[0, 0].detach().cpu()
            bin_prev = binarize_map(prob_prev, 0.5)

            # originals for preview plot
            gt_prev = (np.array(Image.open(fname_to_maskpath[preview_name]).convert('L').resize((256, 256))) > 127).astype(np.uint8) * 255

            raw_prob_np = prob_to_uint8_gray(prob_prev)
            bin_np = (bin_prev.detach().cpu().numpy() * 255).astype(np.uint8)

            # Save on-the-fly plot with epoch number in name
            otf_name = f"epoch_{epoch:03d}_{preview_name}"
            make_2x2_plot_and_save(
                preview_orig_np, gt_prev, raw_prob_np, bin_np,
                titles=["Original", "Ground Truth", "Raw Prob", "Binarized (0.5)"],
                save_path=os.path.join(p_otf, otf_name)
            )

        # save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            if epoch > 25:  # only save after some epochs to avoid early overfitting
                torch.save(model.state_dict(), os.path.join(p_save, "best_nested_unet.pth"))
                print("  → Saved new best model")
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            print(f"  → No improvement for {epochs_without_improvement} epoch(s) (patience={PATIENCE})")

        # periodic checkpoint
        if epoch % SAVE_FREQ_EPOCH == 0:
            torch.save(model.state_dict(), os.path.join(p_save, f"epoch_{epoch}.pth"))
            print(f"  → Checkpoint saved at epoch {epoch}")

        # EARLY STOP: stop training this fold if patience exceeded
        if epochs_without_improvement >= PATIENCE:
            print(f"  → Early stopping triggered on fold {fold} at epoch {epoch} (best val loss: {best_val_loss:.4f})")
            break

    all_train_losses.append(train_losses)
    all_val_losses.append(val_losses)

    # plot loss curves for this fold (match actual #epochs run)
    plt.figure()
    plt.plot(range(1, len(train_losses)+1), train_losses, label='Train Loss')
    plt.plot(range(1, len(val_losses)+1), val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Fold {fold} Loss Curves')
    plt.legend()
    plt.savefig(os.path.join(p_save, 'loss_curve.png'))
    plt.close()

    # ────────────────── Post-training: Full validation sweep with saving + Dice ────────────────── #
    model.eval()
    per_image_dice = {}
    dice_values = []
    with torch.no_grad():
        for imgs, masks, names in tqdm(val_loader, desc=f"Fold{fold} Final Eval", leave=False):
            imgs = imgs.to(DEVICE).float()                 # [B,C,H,W]
            masks = masks.to(DEVICE).unsqueeze(1).float()  # [B,1,H,W]
            probs = model_forward_sigmoid(model, imgs)     # [B,1,H,W]
            preds_bin = (probs > 0.5).float()

            # dice per sample
            dices = dice_coef(preds_bin, masks)            # [B]
            for i, name in enumerate(names):
                d = float(dices[i].item())
                dice_values.append(d)
                per_image_dice[name] = d

                # prepare arrays for saving
                prob_np = prob_to_uint8_gray(probs[i, 0])
                bin_np = (preds_bin[i, 0].cpu().numpy() * 255).astype(np.uint8)

                # original and GT (resized to 256x256 to match)
                ori_img = Image.open(fname_to_imgpath[name]).convert('RGB').resize((256, 256))
                ori_np = np.array(ori_img)
                gt_np = (np.array(Image.open(fname_to_maskpath[name]).convert('L').resize((256, 256))) > 127).astype(np.uint8) * 255

                # save individual artifacts
                Image.fromarray(prob_np).save(os.path.join(p_raw, name))
                Image.fromarray(bin_np).save(os.path.join(p_bin, name))
                ori_img.save(os.path.join(p_ori, name))
                Image.fromarray(gt_np).save(os.path.join(p_gt, name))

                # save final 2×2 plot with dice in filename
                stem, ext = os.path.splitext(name)
                plot_name = f"{stem}_dice{d:.4f}.png"
                make_2x2_plot_and_save(
                    ori_np, gt_np, prob_np, bin_np,
                    titles=["Original", "Ground Truth", "Raw Prob", "Binarized (0.5)"],
                    save_path=os.path.join(p_plots, plot_name)
                )

    fold_mean = float(np.mean(dice_values)) if len(dice_values) else 0.0
    fold_std  = float(np.std(dice_values)) if len(dice_values) else 0.0
    fold_stats[f"fold_{fold}"] = {
        "mean_dice": fold_mean,
        "std_dice": fold_std,
        "num_images": len(dice_values)
    }
    # also store a per-fold file if you want granular records
    with open(os.path.join(p_save, "dice_per_image.json"), "w") as f:
        json.dump({"per_image_dice": per_image_dice,
                   "mean_dice": fold_mean,
                   "std_dice": fold_std}, f, indent=2)

# ────────────────── Cross-fold Dice summary JSON ────────────────── #
fold_means = [fold_stats[k]["mean_dice"] for k in sorted(fold_stats.keys())]
overall_mean_of_means = float(np.mean(fold_means)) if fold_means else 0.0
overall_std_of_means  = float(np.std(fold_means)) if fold_means else 0.0

summary = {
    "folds": fold_stats,
    "overall": {
        "mean_of_fold_means": overall_mean_of_means,
        "std_of_fold_means": overall_std_of_means
    }
}
with open(os.path.join(p_save_root, "dice_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

# Optionally, save aggregated curves here
print("Training complete. All folds done.")
print("Dice summary:", json.dumps(summary, indent=2))
