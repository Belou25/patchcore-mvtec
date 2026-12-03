"""Chargement d'un modèle sauvegardé et analyse d'une image : partagé par l'API et l'interface."""
import base64
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
import torch
from PIL import Image

from methods import PatchCore
from model import DinoV2Extractor, FeatureExtractor


def load_model(path, device=None):
    """Recrée l'extracteur figé, puis charge la banque et les seuils sauvegardés par export_model.py."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    size = ckpt["config"]["image_size"]
    if ckpt["backbone"].startswith("dinov2"):
        extractor = DinoV2Extractor(name=ckpt["backbone"], image_size=size, device=device)
    else:
        extractor = FeatureExtractor(device=device, image_size=size)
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
