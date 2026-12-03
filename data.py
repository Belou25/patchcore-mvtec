"""Chargement de MVTec AD : index des images, Dataset PyTorch et DataLoaders par catégorie."""
import os
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

# Chemin du dataset : variable d'environnement MVTEC_ROOT, sinon dossier local.
DEFAULT_ROOT = os.environ.get("MVTEC_ROOT", "MVTec_AD_dataset")

CATEGORIES = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
              "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]
TEXTURES = ["carpet", "grid", "leather", "tile", "wood"]


def get_data(root=DEFAULT_ROOT, split="train"):
    """Liste les images d'un split ("train" ou "test") de toutes les catégories.

    Chaque image est un dict : chemin, catégorie, label (0 = saine, 1 = défaut),
    type de défaut ("good" pour les saines) et chemin du masque de vérité terrain.
    Le train de MVTec AD ne contient que des pièces saines.
    """
    root = Path(root)
    records = []
    for category in sorted(p for p in root.iterdir() if p.is_dir()):
        split_dir = category / split
        if not split_dir.is_dir():
            continue
        for defect_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            defect = defect_dir.name
            for image in sorted(defect_dir.iterdir()):
                is_good = defect == "good"
                mask = None if is_good else category / "ground_truth" / defect / f"{image.stem}_mask{image.suffix}"
                records.append({
                    "image_path": str(image),
                    "object": category.name,
                    "type": split,
                    "image_name": image.name,
                    "label": 0 if is_good else 1,
                    "label_name": defect,
                    "mask": None if mask is None else str(mask),
                })
    return records


class MVTecDataset(Dataset):
    """Renvoie (image normalisée, label, masque binaire). Le masque d'une pièce saine est vide."""

    def __init__(self, records, transform, mask_transform):
        self.data = records
        self.transform = transform
        self.mask_transform = mask_transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        r = self.data[index]
        img = self.transform(Image.open(r["image_path"]).convert("RGB"))
        if r["label"] == 1:
            mask = (self.mask_transform(Image.open(r["mask"])) > 0.5).float()
        else:
            mask = torch.zeros(1, img.shape[1], img.shape[2])   # même taille que l'image, quelle que soit la résolution
        return img, r["label"], mask


def get_loaders(train_records, test_records, category, transform, mask_transform, batch_size=16):
    """DataLoaders train et test d'une catégorie. Pas de shuffle : l'ordre suit l'index (utile pour les figures)."""
    train = [r for r in train_records if r["object"] == category]
    test = [r for r in test_records if r["object"] == category]
    train_loader = DataLoader(MVTecDataset(train, transform, mask_transform), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(MVTecDataset(test, transform, mask_transform), batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


if __name__ == "__main__":
    train, test = get_data(split="train"), get_data(split="test")
    print(f"train : {len(train)} images saines | test : {len(test)} images "
          f"({sum(r['label'] for r in test)} défauts)")
