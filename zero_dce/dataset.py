"""Loading photos from folders."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def list_images(folder):
    """All image files under a folder (including sub-folders), sorted by path."""
    folder = Path(folder)
    if not folder.is_dir():
        raise SystemExit(f"Folder not found: {folder}")
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def load_rgb(path, size=None, max_side=None):
    """Open a photo as RGB. `size` makes it a square; `max_side` only shrinks big photos."""
    img = Image.open(path).convert("RGB")
    if size:
        img = img.resize((size, size), Image.Resampling.LANCZOS)
    elif max_side and max(img.size) > max_side:
        scale = max_side / max(img.size)
        new_size = (round(img.width * scale), round(img.height * scale))
        img = img.resize(new_size, Image.Resampling.LANCZOS)
    return img


def to_tensor(img):
    """PIL image -> float tensor of shape 3 x H x W with values from 0 to 1."""
    array = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)


class TrainDataset(Dataset):
    """Training photos, resized to size x size and kept in memory."""

    def __init__(self, folder, size=256):
        paths = list_images(folder)
        if not paths:
            raise SystemExit(f"No images found in {folder}")
        print(f"Loading {len(paths)} training photos from {folder} ...")
        self.images = [np.asarray(load_rgb(p, size=size), dtype=np.uint8) for p in paths]
        print("Done loading.")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        array = self.images[index].astype(np.float32) / 255.0
        return torch.from_numpy(array).permute(2, 0, 1)
