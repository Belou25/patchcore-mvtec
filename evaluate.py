import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as T
from pathlib import Path


def report(scores, test_loader, name=""):
    records = test_loader.dataset.data       
    labels = np.array([r["label"] for r in records])
    types = np.array([r["label_name"] for r in records])
    scores = np.asarray(scores)

    results = {"global": roc_auc_score(labels, scores)}
    for t in sorted(set(types) - {"good"}):
        sel = (types == "good") | (types == t)     # les pièces saines + ce seul type de défaut
        results[t] = roc_auc_score(labels[sel], scores[sel])

    print(f"--- {name}")
    for k, v in results.items():
        print(f"  {k:<20} AUROC = {v:.3f}")
    return results

def pixel_auroc(maps, test_loader) : 
    masks = torch.cat([m for _, _, m in test_loader]).squeeze(1)
    assert maps.shape == masks.shape, (masks.shape, maps.shape)
    return roc_auc_score(masks.flatten().numpy().astype(int), maps.flatten().numpy())

def plot_heatmaps(cat, res, n_defects=4, n_good=2):
    o = res[cat]
    recs, scores, maps = o["records"], o["scores"], o["maps"]
    H, W = maps.shape[-2:]                                    # taille réelle des cartes : 224, 320 ou 448
    show_tf = T.Resize((H, W))
    mask_tf = T.Resize((H, W), interpolation=T.InterpolationMode.NEAREST)   # même taille, sans crop
    idx = [i for i, r in enumerate(recs) if r["label"] == 1][:n_defects] + \
          [i for i, r in enumerate(recs) if r["label"] == 0][:n_good]
    vmax = maps.max().item()                                  # même échelle de couleur pour toutes
    fig, axes = plt.subplots(3, len(idx), figsize=(3 * len(idx), 9))
    for j, i in enumerate(idx):
        r = recs[i]
        img = show_tf(Image.open(r["image_path"]).convert("RGB"))
        axes[0, j].imshow(img); axes[0, j].set_title(f'{r["label_name"]}\nscore {scores[i]:.2f}')
        axes[1, j].imshow(img); axes[1, j].imshow(maps[i].float(), cmap="jet", alpha=0.5, vmin=0, vmax=vmax)
        m = mask_tf(Image.open(r["mask"])) if r["label"] == 1 else np.zeros((H, W))
        axes[2, j].imshow(m, cmap="gray")
        for a in axes[:, j]: a.axis("off")

def plot_worst(cat, res, n=3):
    o = res[cat]
    recs, maps = o["records"], o["maps"]
    s = np.asarray(o["scores"]); y = np.array([r["label"] for r in recs])
    H, W = maps.shape[-2:]
    show_tf = T.Resize((H, W))
    mask_tf = T.Resize((H, W), interpolation=T.InterpolationMode.NEAREST)

    defects = np.where(y == 1)[0][np.argsort(s[y == 1])][:n]        # défauts aux scores les plus bas
    goods = np.where(y == 0)[0][np.argsort(-s[y == 0])][:n]         # pièces saines aux scores les plus hauts
    idx = list(defects) + list(goods)

    vmax = maps.max().item()
    fig, axes = plt.subplots(3, len(idx), figsize=(3 * len(idx), 9))
    for j, i in enumerate(idx):
        r = recs[i]
        if r["label"] == 1:   # défaut : combien de pièces saines faudrait-il rejeter pour l'attraper
            kind = "DÉFAUT faible"
            info = f"saines au-dessus : {int(((s >= s[i]) & (y == 0)).sum())}"
        else:                 # pièce saine : son rang parmi les pièces saines (1 = la plus suspecte)
            kind = "SAINE suspecte"
            info = f"rang parmi les saines : {int(((s > s[i]) & (y == 0)).sum()) + 1}"
        img = show_tf(Image.open(r["image_path"]).convert("RGB"))
        axes[0, j].imshow(img)
        axes[0, j].set_title(f'{kind}\n{r["label_name"]} | {Path(r["image_path"]).name}\n'
                             f'score {s[i]:.2f} | {info}', fontsize=8)
        axes[1, j].imshow(img); axes[1, j].imshow(maps[i].float(), cmap="jet", alpha=0.5, vmin=0, vmax=vmax)
        m = mask_tf(Image.open(r["mask"])) if r["label"] == 1 else np.zeros((H, W))
        axes[2, j].imshow(m, cmap="gray")
        for a in axes[:, j]: a.axis("off")
    plt.suptitle(f"{cat} : pires cas"); plt.tight_layout(); plt.show()
