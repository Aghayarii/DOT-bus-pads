import os
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

class SegPairDataset(Dataset):
    """
    Minimal dataset: loads image/mask pairs.
    Images: data/interim/tiles/images/*.png
    Masks:  data/interim/tiles/masks/*.png
    Filenames must match exactly.
    """

    def __init__(self, images_dir, masks_dir, img_size=512, augment=False):
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)

        # collect matches
        self.samples = []
        for img in sorted(self.images_dir.glob("*")):
            if img.suffix.lower() not in [".png", ".jpg", ".jpeg"]:
                continue
            mask = self.masks_dir / img.name
            if mask.exists():
                self.samples.append((img, mask))

        self.img_size = img_size
        self.augment = augment

        self.to_tensor = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor()
        ])
        self.mask_to_tensor = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor()
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]

        img = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        img_t = self.to_tensor(img)
        mask_t = (self.mask_to_tensor(mask) > 0.5).float()  # binarize

        return {"image": img_t, "mask": mask_t}
