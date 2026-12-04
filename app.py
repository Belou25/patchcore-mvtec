"""Interface d'aide au contrôle visuel : on choisit des images, on voit le score, la décision et la zone suspecte.

Deux sources d'images : la galerie du test de MVTec AD (sur la machine qui fait tourner l'app),
ou des images déposées depuis son ordinateur.

Lancement :
    MVTEC_ROOT=/chemin/vers/MVTec_AD_dataset streamlit run app.py
"""
from pathlib import Path

import streamlit as st
from PIL import Image

from data import DEFAULT_ROOT
from inference import analyze, load_model, overlay

COLORS = {"OK": "green", "À REVOIR": "orange", "DÉFAUT": "red"}
GALLERY_COLS = 6

st.set_page_config(page_title="Contrôle qualité - PatchCore", layout="wide")
st.title("Aide au contrôle visuel")
st.caption("PatchCore entraîné uniquement sur des pièces saines. Le contrôleur garde la décision.")

models = sorted(Path("models").glob("*.pt"))
if not models:
    st.error("Aucun modèle dans models/. Lancer d'abord : python export_model.py --category metal_nut")
    st.stop()


@st.cache_resource
def get_model(path):
    return load_model(path)


# ---------- barre latérale : modèle et seuils ----------
path = st.sidebar.selectbox("Modèle", models, format_func=lambda p: p.stem)
model, ckpt = get_model(str(path))
category, t = ckpt["category"], ckpt["thresholds"]
st.sidebar.markdown(f"**Catégorie :** {category}  \n**Backbone :** {ckpt['backbone']}  \n"
                    f"**Résolution :** {ckpt['config']['image_size']} px  \n"
                    f"**AUROC image (test) :** {ckpt['auroc']['global']:.3f}")
st.sidebar.markdown(f"**Zone grise :** {t['t_low']:.3f} à {t['t_high']:.3f}  \n"
                    "En dessous : la pièce passe. Au-dessus : défaut. Entre les deux : à revoir.")

# ---------- choix des images ----------
source = st.radio("Images à analyser", ["Galerie MVTec (test)", "Mes images"], horizontal=True)
to_analyze = []   # liste de (nom, image PIL, chemin du masque vrai ou None)

if source == "Mes images":
    files = st.file_uploader("Images de pièces", type=["png", "jpg", "jpeg", "bmp"], accept_multiple_files=True)
    to_analyze = [(f.name, Image.open(f), None) for f in files or []]
else:
    root = Path(st.sidebar.text_input("Dossier MVTec AD", DEFAULT_ROOT))
    test_dir = root / category / "test"
    if not test_dir.is_dir():
        st.warning(f"Dossier introuvable : {test_dir}. Renseigner le chemin du dataset dans la barre latérale.")
        st.stop()
    defect_types = sorted(p.name for p in test_dir.iterdir() if p.is_dir())
    kind = st.selectbox("Type de pièce (good = saine, sinon type de défaut)", defect_types,
                        index=defect_types.index("good") if "good" in defect_types else 0)
    images = sorted((test_dir / kind).glob("*.png"))
    st.write(f"{len(images)} images. Cocher celles à analyser.")

    for start in range(0, len(images), GALLERY_COLS):
        cols = st.columns(GALLERY_COLS)
        for col, img_path in zip(cols, images[start:start + GALLERY_COLS]):
            col.image(Image.open(img_path).resize((160, 160)), width="stretch")
            if col.checkbox(img_path.name, key=f"{category}/{kind}/{img_path.name}"):
                mask = None if kind == "good" else root / category / "ground_truth" / kind / f"{img_path.stem}_mask.png"
                to_analyze.append((f"{kind}/{img_path.name}", Image.open(img_path), mask))

# ---------- résultats ----------
if to_analyze:
    st.divider()
for name, image, mask in to_analyze:
    out = analyze(model, ckpt, image)
    st.subheader(f"{name} : :{COLORS[out['decision']]}[{out['decision']}]  (score {out['score']:.3f})")
    cols = st.columns(3 if mask is not None else 2)
    cols[0].image(image, caption="Image", width="stretch")
    cols[1].image(overlay(image, out["map"], ckpt["map_max"]), caption="Zones suspectes", width="stretch")
    if mask is not None and mask.exists():
        cols[2].image(Image.open(mask), caption="Défaut réel (vérité terrain)", width="stretch")
    if out["decision"] == "À REVOIR":
        st.info("Score dans la zone grise : à confirmer par un contrôleur. Une pièce saine confirmée "
                "peut être ajoutée à la banque pour réduire les fausses alarmes.")
