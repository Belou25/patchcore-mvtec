"""Métriques (AUROC image et pixel, fausses alarmes à rappel fixé) et figures."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import roc_auc_score


def report(scores, test_loader, name=""):
    """AUROC image globale, puis par type de défaut (les pièces saines contre ce seul type)."""
    records = test_loader.dataset.data
    labels = np.array([r["label"] for r in records])
    types = np.array([r["label_name"] for r in records])
    scores = np.asarray(scores)

    results = {"global": float(roc_auc_score(labels, scores))}
    for t in sorted(set(types) - {"good"}):
        sel = (types == "good") | (types == t)
        results[str(t)] = float(roc_auc_score(labels[sel], scores[sel]))

    print(f"--- {name}")
    for k, v in results.items():
        print(f"  {k:<20} AUROC = {v:.3f}")
    return results


def pixel_auroc(maps, test_loader):
    """AUROC au pixel : chaque pixel de chaque image test est un exemple (défaut ou non)."""
    masks = torch.cat([m for _, _, m in test_loader]).squeeze(1)
    assert maps.shape == masks.shape, (masks.shape, maps.shape)
    return float(roc_auc_score(masks.flatten().numpy().astype(int), maps.flatten().numpy()))


def fa_at_recall(scores, labels, recall):
    """Taux de fausses alarmes au seuil qui détecte au moins `recall` des défauts.
    À rappel 100 %, le seuil est le score du défaut le moins bien noté."""
    s, y = np.asarray(scores), np.asarray(labels)
    t = np.quantile(s[y == 1], 1 - recall, method="lower")
    return float(((s >= t) & (y == 0)).sum() / (y == 0).sum())


def fa_table(outputs, recalls=(1.00, 0.99, 0.95)):
    """Tableau des fausses alarmes par catégorie. `outputs[cat]` doit contenir "scores" et "records"."""
    rows = []
    for cat, o in outputs.items():
        s = np.asarray(o["scores"])
        y = np.array([r["label"] for r in o["records"]])
        row = {"catégorie": cat, "n défauts": int((y == 1).sum()), "n saines": int((y == 0).sum())}
        for rc in recalls:
            row[f"FA @ rappel {rc:.0%}"] = round(fa_at_recall(s, y, rc), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def gray_zone(scores, labels):
    """Seuils de la zone grise : en dessous de t_bas, sain sûr ; au-dessus de t_haut, défaut sûr.
    t_bas = score du défaut le plus faible (aucun défaut raté), t_haut = score de la pièce saine la plus suspecte."""
    s, y = np.asarray(scores), np.asarray(labels)
    t_low, t_high = float(s[y == 1].min()), float(s[y == 0].max())
    return t_low, max(t_low, t_high)


def plot_bars(results, key="global", title=""):
    """Diagramme en barres d'une métrique par catégorie, avec la moyenne en rouge."""
    cats = list(results)
    vals = [results[c][key] for c in cats]
    plt.figure(figsize=(15, 5))
    plt.bar_label(plt.bar(cats, vals, color="skyblue"), fmt="%.3f")
    plt.bar_label(plt.bar("moyenne", np.mean(vals), color="red"), fmt="%.3f")
    plt.ylim(min(0.5, min(vals) - 0.05), 1.02)
    plt.title(title)
    plt.ylabel("AUROC " + ("image" if key == "global" else key))
    plt.show()


def _image_and_mask(r, H, W):
    img = T.Resize((H, W))(Image.open(r["image_path"]).convert("RGB"))
    mask_tf = T.Resize((H, W), interpolation=T.InterpolationMode.NEAREST)
    mask = mask_tf(Image.open(r["mask"])) if r["label"] == 1 else np.zeros((H, W))
    return img, mask


def plot_heatmaps(cat, outputs, n_defects=4, n_good=2):
    """Image, carte d'anomalie superposée et masque vrai, pour quelques défauts et pièces saines."""
    o = outputs[cat]
    recs, scores, maps = o["records"], o["scores"], o["maps"]
    H, W = maps.shape[-2:]
    idx = [i for i, r in enumerate(recs) if r["label"] == 1][:n_defects] + \
          [i for i, r in enumerate(recs) if r["label"] == 0][:n_good]
    vmax = maps.max().item()                                  # même échelle de couleur pour toutes
    fig, axes = plt.subplots(3, len(idx), figsize=(3 * len(idx), 9))
    for j, i in enumerate(idx):
        r = recs[i]
        img, mask = _image_and_mask(r, H, W)
        axes[0, j].imshow(img)
        axes[0, j].set_title(f'{r["label_name"]}\nscore {scores[i]:.2f}')
        axes[1, j].imshow(img)
        axes[1, j].imshow(maps[i].float(), cmap="jet", alpha=0.5, vmin=0, vmax=vmax)
        axes[2, j].imshow(mask, cmap="gray")
        for a in axes[:, j]:
            a.axis("off")
    plt.suptitle(cat)
    plt.tight_layout()
    plt.show()


def plot_worst(cat, outputs, n=3):
    """Les défauts les moins bien notés et les pièces saines les plus suspectes : là où se joue le seuil."""
    o = outputs[cat]
    recs, maps = o["records"], o["maps"]
    s = np.asarray(o["scores"])
    y = np.array([r["label"] for r in recs])
    H, W = maps.shape[-2:]

    defects = np.where(y == 1)[0][np.argsort(s[y == 1])][:n]   # défauts aux scores les plus bas
    goods = np.where(y == 0)[0][np.argsort(-s[y == 0])][:n]    # pièces saines aux scores les plus hauts
    idx = list(defects) + list(goods)

    vmax = maps.max().item()
    fig, axes = plt.subplots(3, len(idx), figsize=(3 * len(idx), 9))
    for j, i in enumerate(idx):
        r = recs[i]
        if r["label"] == 1:   # défaut : combien de pièces saines faudrait-il rejeter pour l'attraper
            kind, info = "DÉFAUT faible", f"saines au-dessus : {int(((s >= s[i]) & (y == 0)).sum())}"
        else:                 # pièce saine : son rang parmi les saines (1 = la plus suspecte)
            kind, info = "SAINE suspecte", f"rang parmi les saines : {int(((s > s[i]) & (y == 0)).sum()) + 1}"
        img, mask = _image_and_mask(r, H, W)
        axes[0, j].imshow(img)
        axes[0, j].set_title(f'{kind}\n{r["label_name"]} | {Path(r["image_path"]).name}\n'
                             f'score {s[i]:.2f} | {info}', fontsize=8)
        axes[1, j].imshow(img)
        axes[1, j].imshow(maps[i].float(), cmap="jet", alpha=0.5, vmin=0, vmax=vmax)
        axes[2, j].imshow(mask, cmap="gray")
        for a in axes[:, j]:
            a.axis("off")
    plt.suptitle(f"{cat} : pires cas")
    plt.tight_layout()
    plt.show()
