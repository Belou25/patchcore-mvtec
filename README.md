# PatchCore sur MVTec AD

Réimplémentation de [PatchCore](https://arxiv.org/abs/2106.08265) (Roth et al., CVPR 2022) pour la détection de défauts sans exemple de défaut, sur le benchmark industriel [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad). Le projet compare un extracteur ResNet et DINOv2, évalue les seuils de décision comme sur une ligne de contrôle, et fournit une API et une interface d'aide au contrôle visuel.

**Résultat principal : 98,8 % d'AUROC image et 98,3 % d'AUROC pixel en moyenne sur les 15 catégories**, contre 99,0 % et 98,1 % dans le papier (PatchCore-10 %).

## Le problème

En contrôle qualité, on dispose de beaucoup d'images de pièces saines et de très peu de défauts, souvent imprévisibles. MVTec AD reproduit cette situation : l'entraînement ne contient que des pièces saines, le test mélange pièces saines et défauts (rayures, fissures, contaminations, pièces manquantes…) avec leurs masques au pixel. 15 catégories : 5 textures (carpet, grid, leather, tile, wood) et 10 objets.

## Méthode

Trois étapes, de la plus simple à PatchCore, toutes avec un réseau pré-entraîné **figé** (aucun fine-tuning) :

1. **GlobalKNN** : chaque image devient un vecteur (moyenne spatiale des couches `layer2` et `layer3` d'un WideResNet50 ImageNet). Score = distance à l'image saine la plus proche.
2. **PatchKNN** : un vecteur par patch (`layer2` + `layer3`, chaque patch moyenné avec ses voisins 3 × 3). Tous les patchs sains vont dans une banque de mémoire. Score d'une image = distance de son patch le plus anormal au patch sain le plus proche. La carte de ces distances localise le défaut.
3. **PatchCore** : PatchKNN + **coreset** (on garde 10 % des patchs, choisis par k-center glouton pour couvrir au mieux la banque) + **score repondéré** (équation 7 du papier).

Enfin, **DINOv2-S** (ViT auto-supervisé) remplace le ResNet comme extracteur, en distance cosinus, en s'inspirant d'[AnomalyDINO](https://arxiv.org/abs/2405.14529).

## Résultats

### AUROC image par catégorie

| Catégorie | GlobalKNN 224 | PatchKNN 224 | PatchCore 224 | **PatchCore 320** | DINOv2 448 | DINOv2 560 |
|---|---|---|---|---|---|---|
| bottle | 0.989 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| cable | 0.814 | 0.998 | 0.995 | 0.986 | 0.972 | 0.970 |
| capsule | 0.897 | 0.985 | 0.984 | 0.993 | 0.965 | 0.984 |
| carpet | 0.582 | 0.996 | 0.997 | 0.997 | 0.998 | 0.996 |
| grid | 0.558 | 0.984 | 0.980 | 0.988 | 1.000 | 1.000 |
| hazelnut | 0.912 | 1.000 | 1.000 | 1.000 | 0.997 | 1.000 |
| leather | 0.760 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| metal_nut | 0.815 | 0.997 | 0.994 | 1.000 | 0.998 | 1.000 |
| pill | 0.945 | 0.942 | 0.945 | 0.957 | 0.983 | 0.983 |
| screw | 0.594 | 0.940 | 0.922 | 0.983 | 0.897 | 0.912 |
| tile | 0.955 | 1.000 | 1.000 | 0.999 | 1.000 | 1.000 |
| toothbrush | 0.964 | 0.936 | 0.936 | 0.942 | 0.975 | 0.975 |
| transistor | 0.890 | 1.000 | 1.000 | 0.998 | 0.960 | 0.969 |
| wood | 0.658 | 0.989 | 0.986 | 0.988 | 1.000 | 0.998 |
| zipper | 0.944 | 0.983 | 0.982 | 0.990 | 0.987 | 0.991 |
| **Moyenne** | **0.818** | **0.983** | **0.981** | **0.988** | **0.982** | **0.985** |
| AUROC pixel moyenne | – | 0.979 | 0.980 | 0.983 | – | – |

Images redimensionnées sans crop (un crop central coupait un défaut de `grid`). Les nombres après le nom de la méthode sont la résolution d'entrée.

**Ce qu'on en retient :**
- **Passer aux patchs fait tout** : de 0,818 à 0,983. Un défaut local est invisible dans une moyenne globale, surtout sur les textures (carpet : 0,58 → 1,00).
- **Le coreset garde la performance avec une banque 10 fois plus petite** (0,983 → 0,981 à 224), donc une recherche plus rapide à l'inférence. En contrepartie, sa construction allonge l'entraînement : de 6 s à 7 min par catégorie selon la taille de la banque, sur une RTX 3070.
- **La résolution aide les petits défauts** : de 224 à 320, screw passe de 0,922 à 0,983.
- **À grille égale (40 × 40), DINOv2 reste 0,3 point sous ResNet (0,985 contre 0,988)**, mais l'écart vient presque entièrement de screw (0,912 contre 0,983) : hors screw, DINOv2 fait 0,990 contre 0,989.
- **DINOv2 et ResNet ne gagnent pas sur les mêmes catégories.** DINOv2 est parfait sur les textures à variabilité naturelle (grid, wood), là où ResNet lève le plus de fausses alarmes. Il est moins bon sur les objets dont l'orientation varie (screw) et sur les défauts fins. En peu d'exemples, il atteint déjà 0,995 en moyenne sur les textures avec une seule image saine.

### Ce que l'AUROC ne dit pas : les fausses alarmes

L'AUROC mesure un classement, sans seuil. Sur une ligne, il faut un seuil. Le tableau donne la part de pièces saines rejetées quand on règle le seuil pour attraper 100 %, 99 % ou 95 % des défauts (PatchCore 320) :

| Catégorie | FA @ rappel 100 % | FA @ rappel 99 % | FA @ rappel 95 % |
|---|---|---|---|
| bottle, hazelnut, leather, metal_nut | 0 % | 0 % | 0 % |
| tile | 3 % | 3 % | 0 % |
| transistor | 2 % | 2 % | 2 % |
| zipper | 9 % | 6 % | 6 % |
| carpet | 18 % | 18 % | 0 % |
| capsule | 22 % | 13 % | 4 % |
| toothbrush | 25 % | 25 % | 25 % |
| cable | 28 % | 28 % | 14 % |
| screw | 29 % | 29 % | 7 % |
| wood | 42 % | 42 % | 16 % |
| grid | 57 % | 57 % | 5 % |
| pill | 73 % | 50 % | 31 % |

Avec 98,8 % d'AUROC moyenne, une catégorie peut quand même rejeter plus de la moitié des pièces saines si l'on ne veut rater aucun défaut : le seuil est dicté par le défaut le moins visible. D'où la **zone grise** de l'interface : en dessous d'un seuil bas la pièce passe, au-dessus d'un seuil haut elle est rejetée, entre les deux un contrôleur décide.

**ResNet et DINOv2 se complètent sur les fausses alarmes** (moyenne sur les 15 catégories) :

| | FA @ rappel 100 % | FA @ rappel 99 % | FA @ rappel 95 % |
|---|---|---|---|
| PatchCore ResNet 320 | **20,5 %** | 18,2 % | **7,3 %** |
| PatchCore DINOv2 560 | 27,4 % | **14,8 %** | 8,6 % |
| Meilleur des deux par catégorie | 14,3 % | 10,4 % | 4,0 % |

DINOv2 supprime les fausses alarmes des textures (grid : 57 % → 0 %, wood : 42 % → 5 %), mais en ajoute sur les objets à orientation variable (screw : 29 % → 71 %) et sur les anomalies de position (transistor : 2 % → 35 %). Ses mauvais scores à rappel 100 % viennent souvent d'un seul défaut très discret : sur zipper, une seule dent écrasée fait 88 % de fausses alarmes, contre 6 % à rappel 99 %.

### Limites observées

- **Anomalies logiques** : deux câbles de la même couleur (`cable_swap`). Chaque zone est normale, c'est la combinaison qui est fausse : une méthode par patchs locaux la voit mal.
- **Variabilité naturelle** : sur le bois, des veines normales mais rares sont signalées. La méthode détecte le rare, pas le défectueux.
- **Acquisition** : reflets du cuivre, grille plus sombre. Ces fausses alarmes se traitent à la prise de vue (éclairage, positionnement), pas dans le modèle.

### Pistes d'amélioration

Détaillées dans la partie 8 du notebook, par cause :
- **orientation variable** (screw) : recaler les pièces dans une pose de référence, ou ajouter des versions tournées des images saines à la banque ;
- **anomalies logiques** (`cable_swap`, `misplaced`) : ajouter un score global de l'image au score par patch, ou des règles métier ;
- **défauts isolés très discrets** : revoir avec le métier le rappel visé, monter en résolution ;
- **textures et variabilité naturelle** : DINOv2, plus de pièces saines en banque, score agrégé sur les 1 % de patchs les plus anormaux ;
- **transverse** : choisir l'extracteur par catégorie, calibrer les seuils sur un lot de validation séparé, boucler avec les opérateurs.

## Utilisation

```bash
uv sync                                  # dépendances + installation du package src/patchcore (Python 3.11+)
export MVTEC_ROOT=/chemin/vers/MVTec_AD_dataset
```

Le dataset se télécharge sur le [site de MVTec](https://www.mvtec.com/company/research/datasets/mvtec-ad). Il est sous licence CC BY-NC-SA 4.0 (usage non commercial) et n'est pas inclus dans ce dépôt.

**Expériences** : `notebooks/PatchCore.ipynb` reproduit toutes les étapes et tous les tableaux.

**Exporter des modèles** (banque de mémoire + seuils de la zone grise, par catégorie). Plusieurs configurations peuvent être mises en file d'attente ; l'avancement et le temps restant s'affichent et sont écrits dans `models/export_log.txt`. Un modèle déjà exporté est sauté, donc une commande interrompue se relance sans tout refaire.

```bash
python scripts/export_models.py --jobs wide_resnet50_2:320 dinov2_vits14_reg:560 --categories all
# en arrière-plan, pour fermer la session :
nohup python scripts/export_models.py --jobs wide_resnet50_2:320 dinov2_vits14_reg:560 > export.out 2>&1 &
tail -f models/export_log.txt
```

Chaque modèle va dans `models/<backbone>_<taille>/<catégorie>.pt`, avec un `summary.csv` par configuration (AUROC, fausses alarmes, zone grise, temps).

**Interface d'aide au contrôle** (Streamlit) : choisir un modèle, ou deux pour les comparer côte à côte, une catégorie, puis des images dans la galerie du test de MVTec AD ou depuis son ordinateur. Pour chaque image : décision, score, zones suspectes et défaut réel.

```bash
streamlit run app/streamlit_app.py
```

Sur une machine distante : `ssh -L 8501:localhost:8501 utilisateur@machine`, puis http://localhost:8501.

**API** (FastAPI), documentation interactive sur http://localhost:8000/docs :

```bash
uvicorn api.main:app --port 8000
curl -F "file=@piece.png" "http://localhost:8000/predict?model=wide_resnet50_2_320&category=metal_nut"
# -> {"score": ..., "decision": "OK" | "À REVOIR" | "DÉFAUT", "thresholds": {...}, "inference_ms": ..., "heatmap_png_base64": "..."}
```

**Tests** (faux dataset, réseau aléatoire : ni le dataset ni les poids ne sont nécessaires) : `pytest -q`

Les seuils de la zone grise sont calculés sur le test de MVTec AD, ce qui convient à une démo. En production, ils se fixeraient sur un lot de validation séparé, avec le responsable qualité.

## Structure

```
├── src/patchcore/          package
│   ├── data.py             index des images, Dataset et DataLoaders par catégorie
│   ├── features.py         extracteurs figés : WideResNet50 (ImageNet) et DINOv2
│   ├── methods.py          GlobalKNN, PatchKNN, PatchCore (coreset, repondération, sauvegarde)
│   ├── evaluate.py         AUROC image et pixel, fausses alarmes, zone grise, figures
│   └── inference.py        chargement des modèles et analyse d'une image
├── notebooks/PatchCore.ipynb   toutes les expériences, une conclusion par partie
├── scripts/export_models.py    export des modèles en file d'attente, avec suivi
├── app/streamlit_app.py        interface d'aide au contrôle (comparaison de modèles)
├── api/main.py                 API FastAPI
├── tests/test_pipeline.py      test de bout en bout
├── models/, results/           sorties (non versionnées)
└── pyproject.toml
```

## Références

- K. Roth et al., [Towards Total Recall in Industrial Anomaly Detection](https://arxiv.org/abs/2106.08265), CVPR 2022.
- M. Oquab et al., [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193), 2023.
- S. Damm et al., [AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2](https://arxiv.org/abs/2405.14529), WACV 2025.
- P. Bergmann et al., [MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection](https://www.mvtec.com/company/research/datasets/mvtec-ad), CVPR 2019.
