"""API d'inférence : une image en entrée, un score, une décision et une carte d'anomalie en sortie.

Lancement (depuis la racine du dépôt) :
    uvicorn api.main:app --port 8000
Documentation interactive : http://localhost:8000/docs
Exemple :
    curl -F "file=@piece.png" "http://localhost:8000/predict?model=wide_resnet50_2_320&category=metal_nut"
"""
import io
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

try:
    import patchcore  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from patchcore.inference import analyze, list_models, load_model, overlay, to_base64_png

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "models"))
app = FastAPI(title="PatchCore - contrôle qualité visuel",
              description="Détection d'anomalies sur une image de pièce (PatchCore, MVTec AD).")


@lru_cache(maxsize=4)
def get_model(family, category):
    path = MODELS_DIR / family / f"{category}.pt"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Modèle introuvable : {path}. Voir GET /models.")
    return load_model(path)


@app.get("/models")
def models():
    """Les familles de modèles exportées et leurs catégories."""
    return list_models(MODELS_DIR)


@app.post("/predict")
async def predict(model: str, category: str, file: UploadFile = File(...), heatmap: bool = True):
    """Score d'anomalie, décision (OK / À REVOIR / DÉFAUT) et, en option,
    carte d'anomalie superposée à l'image (PNG encodé en base64)."""
    try:
        image = Image.open(io.BytesIO(await file.read()))
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Le fichier n'est pas une image lisible.")
    patchcore_model, ckpt = get_model(model, category)
    t0 = time.perf_counter()
    out = analyze(patchcore_model, ckpt, image)
    response = {"model": model, "category": category,
                "score": round(out["score"], 4), "decision": out["decision"],
                "thresholds": {"t_low": out["t_low"], "t_high": out["t_high"]},
                "inference_ms": round(1000 * (time.perf_counter() - t0), 1)}
    if heatmap:
        response["heatmap_png_base64"] = to_base64_png(overlay(image, out["map"], ckpt["map_max"]))
    return response
