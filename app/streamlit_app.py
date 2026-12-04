"""Interface d'aide au contrôle visuel.

On choisit un modèle (ou deux pour les comparer), une catégorie de pièce, puis des images dans la galerie
du test de MVTec AD ou depuis son ordinateur. Pour chaque image : décision, score, zones suspectes
et, pour la galerie, le défaut réel.

Lancement (depuis la racine du dépôt) :
    MVTEC_ROOT=/chemin/vers/MVTec_AD_dataset streamlit run app/streamlit_app.py
"""
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

try:
    import patchcore  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from patchcore.data import DEFAULT_ROOT
from patchcore.inference import analyze, list_models, load_model, overlay

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "models"))
COLORS = {"OK": "green", "À REVOIR": "orange", "DÉFAUT": "red"}
GALLERY_COLS = 6

st.set_page_config(page_title="Contrôle qualité - PatchCore", layout="wide")
st.title("Aide au contrôle visuel")
st.caption("PatchCore entraîné uniquement sur des pièces saines. Le contrôleur garde la décision.")

families = list_models(MODELS_DIR)
if not families:
    st.error(f"Aucun modèle dans {MODELS_DIR}/. Lancer d'abord : "
             "python scripts/export_models.py --jobs wide_resnet50_2:320 --categories metal_nut")
    st.stop()


@st.cache_resource(max_entries=4)
def get_model(path):
    return load_model(path)


# ---------- barre latérale : modèles et catégorie ----------
st.sidebar.header("Modèles")
fam_a = st.sidebar.selectbox("Modèle A", list(families))
compare = st.sidebar.checkbox("Comparer avec un second modèle", value=len(families) > 1, disabled=len(families) < 2)
fam_b = None
if compare and len(families) > 1:
    fam_b = st.sidebar.selectbox("Modèle B", [f for f in families if f != fam_a])
chosen = [fam_a] + ([fam_b] if fam_b else [])

cats = sorted(set.intersection(*(set(families[f]) for f in chosen)))
if not cats:
    st.warning("Aucune catégorie commune à ces deux modèles.")
    st.stop()
category = st.sidebar.selectbox("Catégorie de pièce", cats, index=cats.index("metal_nut") if "metal_nut" in cats else 0)
loaded = {f: get_model(str(MODELS_DIR / f / f"{category}.pt")) for f in chosen}

# ---------- ce que valent les modèles sur cette catégorie ----------
with st.expander(f"Performances sur « {category} » (test MVTec AD)", expanded=True):
    rows = []
    for f, (_, ck) in loaded.items():
        fa = ck.get("fa", {})
        rows.append({"modèle": f, "AUROC image": round(ck["auroc"]["global"], 3),
                     "AUROC pixel": round(ck["auroc"]["pixel"], 3) if "pixel" in ck["auroc"] else None,
                     "FA @ rappel 100 %": f'{fa["1.00"]:.0%}' if fa else None,
                     "FA @ rappel 99 %": f'{fa["0.99"]:.0%}' if fa else None,
                     "FA @ rappel 95 %": f'{fa["0.95"]:.0%}' if fa else None,
                     "zone grise": f'{ck["thresholds"]["t_low"]:.3f} à {ck["thresholds"]["t_high"]:.3f}'})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("FA = part des pièces saines rejetées quand on règle le seuil pour attraper 100 %, 99 % ou 95 % des défauts. "
               "Décision : sous la zone grise la pièce passe, au-dessus elle est rejetée, dedans un contrôleur la regarde.")

with st.expander("Vue d'ensemble : toutes les catégories"):
    tables = []
    for f in chosen:
        p = MODELS_DIR / f / "summary.csv"
        if p.exists():
            t = pd.read_csv(p)[["category", "auroc_image", "auroc_pixel", "fa_100", "fa_99", "fa_95"]]
            tables.append(t.set_index("category").add_prefix(f"{f} | "))
    if tables:
        st.dataframe(pd.concat(tables, axis=1).round(3), width="stretch")
    else:
        st.write("Pas de summary.csv pour ces modèles.")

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
    st.subheader(name)
    has_mask = mask is not None and mask.exists()
    cols = st.columns(1 + int(has_mask) + len(loaded))
    cols[0].image(image, caption="Image", width="stretch")
    if has_mask:
        cols[1].image(Image.open(mask), caption="Défaut réel (vérité terrain)", width="stretch")
    for col, (f, (model, ck)) in zip(cols[1 + int(has_mask):], loaded.items()):
        out = analyze(model, ck, image)
        col.image(overlay(image, out["map"], ck["map_max"]), width="stretch",
                  caption=f"{f} : zones suspectes")
        col.markdown(f"**:{COLORS[out['decision']]}[{out['decision']}]**  \nscore {out['score']:.3f} "
                     f"(zone grise {out['t_low']:.3f} à {out['t_high']:.3f})")
    if not has_mask and mask is None and name.startswith("good/"):
        st.caption("Pièce saine : la bonne décision est OK.")
