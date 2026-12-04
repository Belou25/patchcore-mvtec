"""Construit et sauvegarde des modèles PatchCore, pour une ou plusieurs configurations et catégories.

Chaque configuration (« job ») s'écrit backbone:taille. Les jobs passent l'un après l'autre :
on peut en mettre plusieurs en attente dans une seule commande. Un modèle déjà exporté est sauté,
donc une commande interrompue se relance sans refaire ce qui est fait.

Sortie : models/<backbone>_<taille>/<catégorie>.pt, plus models/<backbone>_<taille>/summary.csv
(AUROC, fausses alarmes, zone grise et temps par catégorie) et models/export_log.txt.

Exemples :
    python scripts/export_models.py --jobs wide_resnet50_2:320 --categories metal_nut
    python scripts/export_models.py --jobs wide_resnet50_2:320 dinov2_vits14_reg:560 --categories all

Pour laisser tourner après déconnexion :
    nohup python scripts/export_models.py --jobs wide_resnet50_2:320 dinov2_vits14_reg:560 > export.out 2>&1 &
    tail -f models/export_log.txt
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    import patchcore  # noqa: F401
except ImportError:   # dépôt non installé : on utilise src/ directement
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from patchcore.data import CATEGORIES, DEFAULT_ROOT, get_data, get_loaders
from patchcore.evaluate import fa_at_recall, gray_zone, pixel_auroc, report
from patchcore.features import build_extractor, patchcore_settings
from patchcore.methods import PatchCore


def fmt(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}" if h else f"{m}min{s:02d}" if m else f"{s}s"


class Progress:
    """Affiche et journalise l'avancement global : étape n/N, temps écoulé, temps restant estimé."""

    def __init__(self, total, log_path):
        self.total, self.done, self.t0 = total, 0, time.time()
        self.log_path = log_path

    def log(self, msg):
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a") as f:
            f.write(line + "\n")

    def step(self, msg, measured=True):
        self.done += 1
        elapsed = time.time() - self.t0
        eta = elapsed / self.done * (self.total - self.done) if measured else float("nan")
        eta_txt = fmt(eta) if eta == eta else "?"
        self.log(f"[{self.done}/{self.total}] {msg} | écoulé {fmt(elapsed)} | reste ~{eta_txt}")


def export_one(model, extractor, train, test, category, backbone, out_path):
    t0 = time.time()
    train_loader, test_loader = get_loaders(train, test, category, extractor.transform, extractor.mask_transform,
                                            batch_size=8 if backbone.startswith("dinov2") else 16)
    model.fit(train_loader)
    t_fit = time.time() - t0
    scores, maps = model.predict(test_loader)
    res = report(scores, test_loader, f"{category} | {backbone} | {model.image_size}")
    res["pixel"] = pixel_auroc(maps, test_loader)

    records = test_loader.dataset.data
    y = np.array([r["label"] for r in records])
    t_low, t_high = gray_zone(scores, y)
    fa = {f"{rc:.2f}": fa_at_recall(scores, y, rc) for rc in (1.00, 0.99, 0.95)}
    model.save(out_path, backbone=backbone, category=category,
               thresholds={"t_low": t_low, "t_high": t_high}, fa=fa, auroc=res,
               map_max=float(maps.max()),
               test_scores=[float(s) for s in scores],
               test_images=[f'{r["label_name"]}/{r["image_name"]}' for r in records])
    return {"category": category, "auroc_image": res["global"], "auroc_pixel": res["pixel"],
            "fa_100": fa["1.00"], "fa_99": fa["0.99"], "fa_95": fa["0.95"],
            "t_low": t_low, "t_high": t_high, "bank_size": len(model.bank),
            "fit_s": round(t_fit, 1), "total_s": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", nargs="+", default=["wide_resnet50_2:320"],
                    help="configurations backbone:taille, exécutées l'une après l'autre")
    ap.add_argument("--categories", nargs="+", default=["all"], help='"all" ou une liste de catégories')
    ap.add_argument("--root", default=DEFAULT_ROOT, help="dossier de MVTec AD")
    ap.add_argument("--out-dir", default="models")
    ap.add_argument("--coreset-ratio", type=float, default=0.1)
    ap.add_argument("--overwrite", action="store_true", help="refaire les modèles déjà exportés")
    args = ap.parse_args()

    cats = CATEGORIES if args.categories == ["all"] else args.categories
    jobs = [(j.split(":")[0], int(j.split(":")[1])) for j in args.jobs]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train, test = get_data(args.root, "train"), get_data(args.root, "test")
    progress = Progress(len(jobs) * len(cats), out_dir / "export_log.txt")
    progress.log(f"Début : {len(jobs)} configuration(s) × {len(cats)} catégorie(s) sur {device}")

    for backbone, size in jobs:
        family_dir = out_dir / f"{backbone}_{size}"
        family_dir.mkdir(exist_ok=True)
        summary_path = family_dir / "summary.csv"
        progress.log(f"=== {backbone} à {size} px -> {family_dir}")
        extractor = build_extractor(backbone, size, device)

        for cat in cats:
            out_path = family_dir / f"{cat}.pt"
            if out_path.exists() and not args.overwrite:
                progress.step(f"{family_dir.name} | {cat} : déjà exporté, sauté", measured=False)
                continue
            model = None
            try:
                model = PatchCore(extractor, image_size=size, coreset_ratio=args.coreset_ratio,
                                  **patchcore_settings(backbone))
                row = export_one(model, extractor, train, test, cat, backbone, out_path)
            except Exception as e:   # une catégorie en échec ne bloque pas la file d'attente
                progress.step(f"{family_dir.name} | {cat} : ÉCHEC {type(e).__name__}: {e}")
                continue
            finally:
                model = None
                if device == "cuda":
                    torch.cuda.empty_cache()
            rows = pd.read_csv(summary_path).to_dict("records") if summary_path.exists() else []
            rows = [r for r in rows if r["category"] != cat] + [row]       # une ligne par catégorie
            pd.DataFrame(rows).to_csv(summary_path, index=False)
            progress.step(f"{family_dir.name} | {cat} : AUROC {row['auroc_image']:.3f} | "
                          f"FA@100% {row['fa_100']:.0%} | {fmt(row['total_s'])}")
        del extractor

    progress.log("Terminé.")


if __name__ == "__main__":
    main()
