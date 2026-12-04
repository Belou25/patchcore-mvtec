"""Chargement des modèles sauvegardés et analyse d'une image : partagé par l'API et l'interface.

Organisation des modèles : models/<backbone>_<taille>/<catégorie>.pt, construits par scripts/export_models.py.
"""
import base64
import io
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
import torch
from PIL import Image

from .features import build_extractor
from .methods import PatchCore

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def list_models(models_dir="models"):
    """{famille de modèles: [catégories disponibles]}, par exemple {"wide_resnet50_2_320": ["bottle", ...]}."""
    out = {}
    for d in sorted(Path(models_dir).glob("*")):
        cats = sorted(p.stem for p in d.glob("*.pt"))
        if d.is_dir() and cats:
            out[d.name] = cats
    return out


@lru_cache(maxsize=4)
def get_extractor(backbone, image_size, device=DEVICE):
    """Un seul extracteur par (backbone, taille), partagé par toutes les catégories."""
    return build_extractor(backbone, image_size, device)


def load_model(path, device=DEVICE):
    """Recrée l'extracteur figé, puis charge la banque et les seuils sauvegardés."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    extractor = get_extractor(ckpt["backbone"], ckpt["config"]["image_size"], device)
    model, ckpt = PatchCore.load(path, extractor)
    return model, ckpt


def decide(score, t_low, t_high):
    """Trois issues, comme sur une ligne de contrôle : en dessous de t_bas, la pièce passe ;
    au-dessus de t_haut, elle est rejetée ; entre les deux, un contrôleur la regarde."""
    if score < t_low:
        return "OK"
    if score > t_high:
        return "DÉFAUT"
    return "À REVOIR"


def analyze(model, ckpt, image):
    """Image PIL -> score, décision et carte d'anomalie (tableau S×S)."""
    x = model.extractor.transform(image.convert("RGB")).unsqueeze(0)
    scores, maps = model.predict_batch(x)
    score = float(scores[0])
    t_low, t_high = ckpt["thresholds"]["t_low"], ckpt["thresholds"]["t_high"]
    return {"score": score, "decision": decide(score, t_low, t_high),
            "t_low": t_low, "t_high": t_high, "map": maps[0].cpu().numpy()}


def overlay(image, heatmap, vmax, alpha=0.5):
    """Superpose la carte d'anomalie (colormap jet) à l'image, à la taille de la carte."""
    size = heatmap.shape[::-1]
    base = np.asarray(image.convert("RGB").resize(size), dtype=np.float32) / 255
    colored = cm.jet(np.clip(heatmap / vmax, 0, 1))[..., :3]
    return Image.fromarray(np.uint8(255 * ((1 - alpha) * base + alpha * colored)))


def to_base64_png(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()
