"""Construit le modèle PatchCore d'une catégorie et le sauvegarde pour l'API et l'interface.

Les seuils de la zone grise sont calculés sur le test de MVTec AD : c'est acceptable pour une démo,
mais en production ils se fixeraient sur un lot de validation séparé, avec le métier.

Exemple :
    python export_model.py --category metal_nut --image-size 320 --out models/metal_nut.pt
    python export_model.py --category wood --backbone dinov2_vits14_reg --image-size 560
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from data import DEFAULT_ROOT, get_data, get_loaders
from evaluate import fa_at_recall, gray_zone, report
from methods import PatchCore
from model import DinoV2Extractor, FeatureExtractor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--backbone", default="wide_resnet50_2", help="wide_resnet50_2 ou dinov2_vits14_reg")
    ap.add_argument("--image-size", type=int, default=320)
    ap.add_argument("--coreset-ratio", type=float, default=0.1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dino = args.backbone.startswith("dinov2")
    if dino:
        extractor = DinoV2Extractor(name=args.backbone, image_size=args.image_size, device=device)
        model = PatchCore(extractor, image_size=args.image_size, coreset_ratio=args.coreset_ratio,
                          smooth=False, normalize=True)
    else:
        extractor = FeatureExtractor(device=device, image_size=args.image_size)
        model = PatchCore(extractor, image_size=args.image_size, coreset_ratio=args.coreset_ratio)

    train_loader, test_loader = get_loaders(get_data(args.root, "train"), get_data(args.root, "test"),
                                            args.category, extractor.transform, extractor.mask_transform,
                                            batch_size=8 if dino else 16)
    model.fit(train_loader)
    scores, maps = model.predict(test_loader)
    res = report(scores, test_loader, f"{args.category} | {args.backbone} | {args.image_size}")

    y = np.array([r["label"] for r in test_loader.dataset.data])
    t_low, t_high = gray_zone(scores, y)
    print(f"  zone grise : [{t_low:.3f}, {t_high:.3f}] | FA @ rappel 100 % = {fa_at_recall(scores, y, 1.0):.3f}")

    out = Path(args.out or f"models/{args.category}_{args.backbone}_{args.image_size}.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out, backbone=args.backbone, category=args.category,
               thresholds={"t_low": t_low, "t_high": t_high},
               score_max=float(np.max(scores)),      # échelle de couleur des cartes dans l'interface
               map_max=float(maps.max()), auroc=res)
    print(f"  modèle sauvegardé : {out}")


if __name__ == "__main__":
    main()
