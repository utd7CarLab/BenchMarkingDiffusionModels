

import os
import json
import random
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image

import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.model_selection import train_test_split
from med_seg_diff_pytorch import Unet, MedSegDiff


import albumentations as A
from albumentations.pytorch import ToTensorV2




image_size = (256, 256)  # example size

train_transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    ToTensorV2()
])

val_transform = A.Compose([
    # A.Resize(image_size[0], image_size[1]),
    A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ToTensorV2()
])


class SegmentationDataset(Dataset):
    def __init__(self, data_list, transform=None):
        self.data_list = data_list
        self.transform = transform

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        image_path = self.data_list[idx]['image']
        mask_path = self.data_list[idx]['mask']

        image = np.array(Image.open(image_path).resize((256, 256)).convert('RGB'))
        mask = np.array(Image.open(mask_path).resize((256, 256)).convert('L'))  # grayscale

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        # print(image.shape, mask.shape)
        # mask = mask.float()/255
        # image = image.float()/255
        # print(image.max(), image.min())
        # print(mask.max(), mask.min())
        return image, mask

# ========== SETTINGS ==========
device = 'cuda:0'

signature = 'IRF'

fold = [1,2,3,4,5]

for k in fold:
    base_path = r"path/to/folder/which/has/mapping/for/folds/for5CrossValidation"

    json_path = os.path.join(base_path, signature, f"fold_{str(k)}.json")
    output_dir = os.path.join(base_path, signature, f"output_fold_{str(k)}")

    os.makedirs(output_dir, exist_ok=True)

    batch_size = 2
    num_epochs = 500
    patience = 500
    learning_rate = 1e-4

    # ========== LOAD JSON AND SPLIT ==========
    with open(json_path, 'r') as f:
        data = json.load(f)


    train_data = data['train']
    val_data = data['test']  # Already provided!

    train_dataset = SegmentationDataset(train_data, transform=train_transform)
    val_dataset = SegmentationDataset(val_data, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # ========== MODEL ==========
    model = Unet(
        dim=64,
        image_size=image_size[0],
        mask_channels=1,
        input_img_channels=3,
        dim_mults=(1, 2, 4, 8)
    ).to(device)

    diffusion = MedSegDiff(model, timesteps=1000).to(device)
    optimizer = optim.Adam(diffusion.parameters(), lr=learning_rate)

    # ========== TRAINING ==========
    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(num_epochs):
        diffusion.train()
        train_loss = 0.0

        for input_imgs, segmented_imgs in tqdm(train_loader, desc=f'Training Epoch {epoch+1}'):
            input_imgs, segmented_imgs = input_imgs.to(device), segmented_imgs.to(device)
            optimizer.zero_grad()
            loss = diffusion(segmented_imgs, input_imgs)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # -------- Validation --------
        diffusion.eval()
        val_loss = 0.0

        with torch.no_grad():
            for input_imgs, segmented_imgs in tqdm(val_loader, desc=f'Validating Epoch {epoch+1}'):
                input_imgs, segmented_imgs = input_imgs.to(device), segmented_imgs.to(device)
                loss = diffusion(segmented_imgs, input_imgs)
                val_loss += loss.item()

        val_loss /= len(val_loader)

        # -------- Logging & Saving --------
        if epoch % 5 == 0:
            print(f'\nEpoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')
            torch.save(diffusion, os.path.join(output_dir, f'model_epoch_{epoch+1}.pth'))

            # Sample & Save
            sample_input_imgs, _ = next(iter(val_loader))
            sample_input_imgs = sample_input_imgs[:2].to(device)
            pred = diffusion.sample(sample_input_imgs)

            for i in range(len(sample_input_imgs)):
                input_img_np = sample_input_imgs[i].cpu().permute(1, 2, 0).numpy()
                pred_np = pred[i].cpu().squeeze().numpy()

                plt.imsave(os.path.join(output_dir, f"epoch_{epoch+1}_input_{i}.png"), input_img_np)
                plt.imsave(os.path.join(output_dir, f"epoch_{epoch+1}_pred_{i}.png"), pred_np, cmap='gray')

        # -------- Early Stopping --------
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(diffusion, os.path.join(output_dir, 'best_model.pth'))
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered.")
                break

    print("Training complete.")
