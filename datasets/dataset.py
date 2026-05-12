import os
import cv2
import torch
import rasterio
import numpy as np
from torch.utils.data import Dataset


class BuildingDamageDataset(Dataset):

    def __init__(self, pre_dir, post_dir, mask_dir):

        self.pre_dir = pre_dir
        self.post_dir = post_dir
        self.mask_dir = mask_dir

        self.images = os.listdir(pre_dir)

    def __len__(self):
        return len(self.images)

    def read_tif(self, path):

        with rasterio.open(path) as src:
            image = src.read()

        image = np.transpose(image, (1, 2, 0))

        return image

    def __getitem__(self, idx):

        image_name = self.images[idx]

        # Read images
        pre_image = self.read_tif(
            os.path.join(self.pre_dir, image_name)
        )

        post_image = self.read_tif(
            os.path.join(self.post_dir, image_name)
        )

        mask = self.read_tif(
            os.path.join(self.mask_dir, image_name)
        )

        # Resize
        pre_image = cv2.resize(pre_image, (128, 128))

        post_image = cv2.resize(post_image, (128, 128))

        mask = cv2.resize(mask, (128, 128))

        # Augmentations
        if np.random.rand() > 0.5:

            pre_image = np.fliplr(pre_image)

            post_image = np.fliplr(post_image)

            mask = np.fliplr(mask)

        if np.random.rand() > 0.5:

            pre_image = np.flipud(pre_image)

            post_image = np.flipud(post_image)

            mask = np.flipud(mask)

        # Handle channels
        if len(post_image.shape) == 2:
            post_image = np.expand_dims(post_image, axis=-1)

        if post_image.shape[-1] == 1:
            post_image = np.repeat(post_image, 3, axis=-1)

        # Binary mask
        mask = (mask > 0).astype(np.float32)

        # Normalize
        pre_image = pre_image.astype(np.float32) / 255.0

        post_image = post_image.astype(np.float32) / 255.0

        # Concatenate
        combined = np.concatenate(
            [pre_image, post_image],
            axis=-1
        )

        # HWC -> CHW
        combined = np.transpose(combined, (2, 0, 1))

        # Tensor conversion
        combined = torch.tensor(
            combined,
            dtype=torch.float32
        )

        mask = torch.tensor(
            mask,
            dtype=torch.float32
        )

        if len(mask.shape) == 2:
            mask = mask.unsqueeze(0)

        return combined, mask