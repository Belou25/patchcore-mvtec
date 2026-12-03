"""API d'inférence : une image en entrée, un score, une décision et une carte d'anomalie en sortie.

Lancement :
    MODEL_PATH=models/metal_nut_wide_resnet50_2_320.pt uvicorn api:app --port 8000
Test :
    curl -F "file=@piece.png" http://localhost:8000/predict
"""
import io
import os
import time

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from inference import analyze, load_model, overlay, to_base64_png

MODEL_PATH = os.environ.get("MODEL_PATH", "models/model.pt")
app = FastAPI(title="PatchCore - contrôle qualité visuel",
              description="Détection d'anomalies sur une image de pièce (PatchCore, MVTec AD).")
model, ckpt = load_model(MODEL_PATH)


@app.get("/health")
def health():
    """Ce que le service a chargé : catégorie, backbone, résolution et seuils."""
    return {"status": "ok", "category": ckpt["category"], "backbone": ckpt["backbone"],
            "image_size": ckpt["config"]["image_size"], "thresholds": ckpt["thresholds"]}


@app.post("/predict")
async def predict(file: UploadFile = File(...), heatmap: bool = True):
    """Renvoie le score d'anomalie, la décision (OK / À REVOIR / DÉFAUT) et, en option,
    la carte d'anomalie superposée à l'image (PNG encodé en base64)."""
    try:
        image = Image.open(io.BytesIO(await file.read()))
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Le fichier n'est pas une image lisible.")
    t0 = time.perf_counter()
    out = analyze(model, ckpt, image)
    response = {"score": round(out["score"], 4), "decision": out["decision"],
                "thresholds": {"t_low": out["t_low"], "t_high": out["t_high"]},
                "inference_ms": round(1000 * (time.perf_counter() - t0), 1)}
    if heatmap:
        response["heatmap_png_base64"] = to_base64_png(overlay(image, out["map"], ckpt["map_max"]))
    return response
