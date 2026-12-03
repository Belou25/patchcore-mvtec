"""Interface d'aide au contrôle visuel : on dépose une image, on voit le score, la décision et la zone suspecte.

Lancement :
    streamlit run app.py
"""
from pathlib import Path

import streamlit as st
from PIL import Image

from inference import analyze, load_model, overlay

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


path = st.sidebar.selectbox("Modèle", models, format_func=lambda p: p.stem)
model, ckpt = get_model(str(path))
t = ckpt["thresholds"]
st.sidebar.markdown(f"**Catégorie :** {ckpt['category']}  \n**Backbone :** {ckpt['backbone']}  \n"
                    f"**Résolution :** {ckpt['config']['image_size']} px  \n"
                    f"**AUROC image (test) :** {ckpt['auroc']['global']:.3f}")
st.sidebar.markdown(f"**Zone grise :** {t['t_low']:.3f} à {t['t_high']:.3f}  \n"
                    "En dessous : la pièce passe. Au-dessus : défaut. Entre les deux : à revoir.")

files = st.file_uploader("Images de pièces", type=["png", "jpg", "jpeg", "bmp"], accept_multiple_files=True)
colors = {"OK": "green", "À REVOIR": "orange", "DÉFAUT": "red"}

for f in files or []:
    image = Image.open(f)
    out = analyze(model, ckpt, image)
    st.subheader(f"{f.name} : :{colors[out['decision']]}[{out['decision']}]  (score {out['score']:.3f})")
    c1, c2 = st.columns(2)
    c1.image(image, caption="Image", width="stretch")
    c2.image(overlay(image, out["map"], ckpt["map_max"]), caption="Zones suspectes", width="stretch")
    if out["decision"] == "À REVOIR":
        st.info("Score dans la zone grise : à confirmer par un contrôleur. Une pièce saine confirmée "
                "peut être ajoutée à la banque pour réduire les fausses alarmes.")
