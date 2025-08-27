
from PIL import Image
import matplotlib.pyplot as plt
import torch
from torchvision import transforms
from torch.utils.data import DataLoader, random_split
import os
import random
import numpy as np
import torchvision.transforms.functional as TF
from scipy.ndimage import gaussian_filter, map_coordinates


class ImageMaskDataset(torch.utils.data.Dataset):
    def __init__(self, image_paths, mask_paths, transform=None):
        """
        Args:
            image_paths (list): List of paths to the images.
            mask_paths (list): List of paths to the masks.
            transform (callable, optional): A function/transform to apply to the images and masks.
        """
        if len(image_paths) != len(mask_paths):
            raise ValueError("Number of images and masks must be the same!")

        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        # Load image and mask
        image = Image.open(img_path).convert('L')
        mask = Image.open(mask_path).convert('L')  # Assuming masks are grayscale

        if self.transform:
            # Apply transform to both image and mask
            image, mask = self.transform(image, mask)

        return {'image': image, 'mask': mask, 'img_f': os.path.basename(img_path), 'mask_f': os.path.basename(mask_path)}

# Custom elastic transform function (for both image and mask)
def elastic_transform(image, mask, alpha=1.0, sigma=10.0, random_state=None):
    random_state = np.random.RandomState(random_state)
    shape = image.size[::-1]  # (height, width)

    # Generate random displacement field
    dx = gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma, mode="constant", cval=0)
    dy = gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma, mode="constant", cval=0)

    # Apply random displacement
    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    map_x = np.clip(x + dx, 0, shape[1] - 1)
    map_y = np.clip(y + dy, 0, shape[0] - 1)

    # Interpolation for image and mask
    distorted_image = map_coordinates(np.array(image), [map_y, map_x], order=1, mode='reflect')
    distorted_mask = map_coordinates(np.array(mask), [map_y, map_x], order=1, mode='reflect')

    # Convert back to PIL images
    image = Image.fromarray(distorted_image)
    mask = Image.fromarray(distorted_mask)

    return image, mask


class SegmentationTransforms:
    def __init__(self, output_size=(256, 256)):
        self.output_size = output_size
        self.transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(360),  # Random rotation between 0 and 360 degrees
            transforms.RandomResizedCrop(self.output_size, scale=(0.8, 1.0)),  # Random resize and crop
            transforms.ColorJitter(brightness=0.2),  # For images only (brightness adjustment)
        ])

    def __call__(self, image, mask):
        """
        Apply augmentations to both the image and the mask while maintaining their alignment.
        """
        # Apply the same flip and rotation to both image and mask
        image, mask = self.apply_flip_rotation(image, mask)

        # Apply elastic transform to both image and mask
        image, mask = elastic_transform(image, mask)

        # Convert mask to tensor (but image will be converted later)
        mask = transforms.ToTensor()(mask)

        # Apply brightness adjustment only to the image (if needed)
        image = transforms.ColorJitter(brightness=0.2)(image)

        # Convert image to tensor and return both image and mask as tensors
        image = transforms.ToTensor()(image)

        return image, mask

    def apply_flip_rotation(self, image, mask):
        """
        Apply the same flip and rotation to both the image and the mask to maintain alignment.
        """
        # Randomly decide to flip horizontally or vertically, and apply the same to both image and mask
        if random.random() > 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
        if random.random() > 0.5:
            image = TF.vflip(image)
            mask = TF.vflip(mask)

        # Random rotation (same angle for both image and mask)
        angle = random.uniform(0, 10)  # Random angle
        image = TF.rotate(image, angle)
        mask = TF.rotate(mask, angle)

        return image, mask