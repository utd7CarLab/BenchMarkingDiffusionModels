import os
from glob import glob
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
# clone the transunet github repo to import below files
from TransUNet.networks.vit_seg_modeling import VisionTransformer as ViT_seg, CONFIGS as CONFIGS_ViT_seg
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
import matplotlib.pyplot as plt
import json
import time


# ─── EDIT THESE ─────────────────────────────────────────────────────────────────
p_save_root = r"path/to/save/folder"
DEVICE             = "cuda:3" if torch.cuda.is_available() else "cpu"
# data root and signature
# sig = "SRF"
for sig in ["SRF", "IRF", "PED"]:
    p_data_root = os.path.join(r"path/to/folder/which/has/mapping/for/folds/for5CrossValidation", sig)
    p_save_root = os.path.join(p_save_root, sig)

    # model & data
    VIT_NAME           = "R50-ViT-B_16"
    VIT_PATCHES_SIZE   = 16
    IMG_SIZE           = 256
    NUM_CLASSES        = 1
    N_SKIP             = 3

    # training
    LR                 = 1e-4
    BATCH_SIZE         = 4
    NUM_EPOCHS         = 250
    WEIGHT_DECAY       = 1e-5
    SAVE_FREQ_EPOCH    = 5

    # EARLY STOP: number of epochs to wait without val-loss improvement
    PATIENCE           = 50
    # ────────────────────────────────────────────────────────────────────────────────

    class SegmentationDataset(Dataset):
        def __init__(self, data_list, transform=None):
            self.data_list = data_list
            self.transform = transform

        def __len__(self):
            return len(self.data_list)

        def __getitem__(self, idx):
            image_path = self.data_list[idx]['image']
            mask_path = self.data_list[idx]['mask']

            image = np.array(Image.open(image_path).convert('RGB').resize((256, 256))) / 255.0
            mask = (np.array(Image.open(mask_path).convert('L').resize((256, 256))) > 127)*1.0

            if self.transform:
                augmented = self.transform(image=image, mask=mask)
                image = augmented['image']
                mask = augmented['mask']

            # return NHWC image, mask and filename
            return image, mask, os.path.basename(image_path)

    # augmentations
    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        # A.VerticalFlip(p=0.5),
        # A.RandomRotate90(p=0.5),
        A.Normalize(),
        ToTensorV2()
    ])

    # build model
    cfg = CONFIGS_ViT_seg[VIT_NAME]
    cfg.n_classes    = NUM_CLASSES
    cfg.n_skip       = N_SKIP
    cfg.patches.size = (VIT_PATCHES_SIZE, VIT_PATCHES_SIZE)
    # initialize model

    # create save dir
    os.makedirs(p_save_root, exist_ok=True)

    # training across folds
    all_train_losses = []
    all_val_losses = []
    for fold in range(1, 6):
        # optimizer and loss and loss and loss
        torch.backends.cudnn.benchmark = True
        criterion = nn.BCEWithLogitsLoss()
        model = ViT_seg(cfg, img_size=IMG_SIZE, num_classes=NUM_CLASSES).to(DEVICE)
        npy_path = r"path/to/ckpt"
        model.load_from(weights=np.load(npy_path))
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

        print(f"\n=== Fold {fold} ===")
        p_save = os.path.join(p_save_root, f"fold_{fold}")
        os.makedirs(p_save, exist_ok=True)

        # load mapping
        mapping_file = os.path.join(p_data_root, f'fold_{fold}.json')
        with open(mapping_file, 'r') as f:
            data = json.load(f)
        train_data = data['train']
        val_data = data['test']

        train_ds = SegmentationDataset(train_data, transform=train_transform)
        val_ds = SegmentationDataset(val_data, transform=A.Compose([A.Normalize(), ToTensorV2()]))

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=True)

        best_val_loss = float('inf')
        train_losses, val_losses = [], []

        # EARLY STOP: reset patience counter for this fold
        epochs_without_improvement = 0

        for epoch in range(1, NUM_EPOCHS+1):
            # Training
            model.train()
            running_train_loss = 0.0
            for imgs, masks, _ in tqdm(train_loader, desc=f"Fold{fold} Epoch{epoch} Train", leave=False):
                imgs = imgs.to(DEVICE)
                # NHWC -> NCHW
                # imgs = imgs.permute(0, 3, 1, 2).float()
                # print(imgs.shape, masks.shape)
                masks = masks.to(DEVICE).unsqueeze(1).float()

                optimizer.zero_grad()
                outputs = model(imgs)
                loss = criterion(outputs, masks)
                loss.backward()
                optimizer.step()
                running_train_loss += loss.item() * imgs.size(0)

            avg_train_loss = running_train_loss / len(train_loader.dataset)
            train_losses.append(avg_train_loss)
            print(f"Epoch {epoch}/{NUM_EPOCHS} — Train Loss: {avg_train_loss:.4f}")

            # Validation & inference
            model.eval()
            running_val_loss = 0.0
            with torch.no_grad():
                for imgs, masks, names in tqdm(val_loader, desc=f"Fold{fold} Epoch{epoch} Val", leave=False):
                    imgs = imgs.to(DEVICE).float()
                    masks = masks.to(DEVICE).unsqueeze(1).float()

                    outputs = model(imgs)  # shape: [N, 1, H, W]
                    loss = criterion(outputs, masks)
                    running_val_loss += loss.item() * imgs.size(0)

                    # Apply sigmoid and threshold
                    probs = torch.sigmoid(outputs)  # [N, 1, H, W]
                    preds = (probs > 0.5).float()   # binary mask

                for pred, name in zip(preds, names):
                    pred_np = pred.squeeze().cpu().numpy() * 255  # shape: [H, W], values 0 or 255
                    pred_img = Image.fromarray(pred_np.astype(np.uint8))
                    pred_img.save(os.path.join(p_save, name))

            avg_val_loss = running_val_loss / len(val_loader.dataset)
            val_losses.append(avg_val_loss)
            print(f"             Val   Loss: {avg_val_loss:.4f}")

            # save best model
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                if epoch > 50:  # only save after some epochs to avoid early overfitting
                    torch.save(model.state_dict(), os.path.join(p_save, "best_transunet.pth"))
                print("  → Saved new best model")
                # EARLY STOP: improvement found; reset counter
                epochs_without_improvement = 0
            else:
                # EARLY STOP: no improvement; increment counter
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

    # Optionally, save aggregated curves here
    print("Training complete. All folds done.")
