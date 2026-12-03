"""Méthodes de détection d'anomalies par plus proche voisin, de la plus simple à PatchCore.

- GlobalKNN : un vecteur par image (moyenne spatiale), distance au plus proche voisin sain.
- PatchKNN  : un vecteur par patch, banque complète, score = patch le plus anormal.
- PatchCore : PatchKNN + coreset (section 3.2) + score repondéré (équation 7), d'après
  Roth et al., « Towards Total Recall in Industrial Anomaly Detection », CVPR 2022.
"""
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, Subset


class GlobalKNN:
    """Baseline : chaque image devient un seul vecteur (moyenne spatiale de layer2 et layer3)."""

    def __init__(self, extractor, layers=("layer2", "layer3")):
        self.extractor = extractor
        self.layers = layers
        self.bank = None

    @torch.no_grad()
    def embed(self, loader):
        vecs = []
        for imgs, *_ in loader:
            out = self.extractor(imgs)
            vecs.append(torch.cat([out[l].mean(dim=(2, 3)) for l in self.layers], dim=1))
        return torch.cat(vecs)

    def fit(self, train_loader):
        self.bank = self.embed(train_loader)

    def predict(self, test_loader):
        d = torch.cdist(self.embed(test_loader), self.bank)
        return d.min(dim=1).values.cpu().numpy()


def locally_aware_features(out, smooth=True):
    """Section 3.1 : layer2 + layer3, chaque patch moyenné avec ses voisins 3×3,
    layer3 remis à la résolution de layer2, puis concaténation (1536 canaux)."""
    l2, l3 = out["layer2"], out["layer3"]
    if smooth:
        l2 = F.avg_pool2d(l2, kernel_size=3, stride=1, padding=1)
        l3 = F.avg_pool2d(l3, kernel_size=3, stride=1, padding=1)
    l3 = F.interpolate(l3, size=l2.shape[-2:], mode="bilinear", align_corners=False)
    return torch.cat([l2, l3], dim=1)


def to_heatmap(dist_grid, image_size, sigma=4):
    """Grille de distances (N, h, w) -> carte d'anomalie (N, S, S) : interpolation bilinéaire + flou gaussien."""
    maps = F.interpolate(dist_grid.unsqueeze(1), size=(image_size, image_size), mode="bilinear", align_corners=False)
    return TF.gaussian_blur(maps, kernel_size=33, sigma=sigma).squeeze(1)


class PatchKNN:
    """PatchCore sans coreset ni repondération : 100 % des patchs du train vont en banque."""

    def __init__(self, extractor, image_size=224):
        self.extractor = extractor
        self.image_size = image_size
        self.bank = None

    @torch.no_grad()
    def embed(self, loader):
        return torch.cat([locally_aware_features(self.extractor(imgs)) for imgs, *_ in loader])

    def fit(self, train_loader):
        feats = self.embed(train_loader)                       # (N, C, h, w)
        self.bank = feats.permute(0, 2, 3, 1).reshape(-1, feats.shape[1])   # (N·h·w, C)

    @torch.no_grad()
    def predict(self, test_loader):
        feats = self.embed(test_loader)
        N, C, h, w = feats.shape
        grids = []
        for i in range(N):
            q = feats[i].permute(1, 2, 0).reshape(-1, C)
            grids.append(torch.cdist(q, self.bank).min(dim=1).values.reshape(h, w))
        grids = torch.stack(grids)
        scores = grids.flatten(1).max(dim=1).values           # score = distance du patch le plus anormal
        return scores.cpu().numpy(), to_heatmap(grids, self.image_size).cpu()


def greedy_coreset(bank, ratio=0.1, proj_dim=128, chunk=100_000):
    """Section 3.2 : sous-ensemble qui couvre au mieux la banque (k-center glouton).
    La sélection se fait sur une projection aléatoire (Johnson-Lindenstrauss),
    puis on garde les vecteurs complets des patchs choisis."""
    n_keep = max(1, int(ratio * len(bank)))
    W = torch.randn(bank.shape[1], proj_dim, device=bank.device)
    proj = torch.cat([bank[i:i + chunk].float() @ W for i in range(0, len(bank), chunk)])   # (M, 128)
    idx = [torch.randint(len(bank), (1,)).item()]
    min_d = torch.cdist(proj, proj[idx]).squeeze(1)            # distance de chaque patch au coreset
    for _ in range(n_keep - 1):
        i = torch.argmax(min_d).item()                         # le patch le plus mal couvert
        idx.append(i)
        min_d = torch.minimum(min_d, torch.cdist(proj, proj[i:i + 1]).squeeze(1))
    return bank[idx]


class PatchCore:
    """PatchCore complet. Fonctionne avec FeatureExtractor (ResNet) ou DinoV2Extractor (ViT)."""

    def __init__(self, extractor, image_size=224, coreset_ratio=0.1, num_neighbors=9,
                 reweight=True, chunk=50_000, sigma=4, smooth=True, normalize=False):
        self.extractor = extractor
        self.image_size = image_size        # taille des cartes en sortie (= taille d'entrée du réseau)
        self.coreset_ratio = coreset_ratio  # 1.0 = banque complète
        self.b = num_neighbors              # b de l'équation (7)
        self.reweight = reweight
        self.chunk = chunk                  # taille des morceaux de banque pour la recherche
        self.sigma = sigma                  # flou gaussien des cartes
        self.smooth = smooth                # voisinage 3×3 (section 3.1)
        self.normalize = normalize          # True : vecteurs normés -> distance équivalente au cosinus
        self.bank = None

    # ---------- section 3.1 : features locales ----------
    def _features(self, imgs):
        out = self.extractor(imgs)
        if "patch" in out:                  # ViT (DINO) : une seule grille de jetons, déjà contextualisés par l'attention
            f = out["patch"]
            if self.smooth:
                f = F.avg_pool2d(f, kernel_size=3, stride=1, padding=1)
        else:                               # ResNet : layer2 + layer3
            f = locally_aware_features(out, self.smooth)
        if self.normalize:
            f = F.normalize(f, dim=1)
        return f

    # ---------- section 3.2 : banque de mémoire + coreset ----------
    @torch.no_grad()
    def fit(self, train_loader):
        bank = []
        for imgs, *_ in train_loader:       # batch par batch, en float16 pour tenir en mémoire GPU
            f = self._features(imgs)
            bank.append(f.permute(0, 2, 3, 1).reshape(-1, f.shape[1]).half())
        bank = torch.cat(bank)
        if self.coreset_ratio < 1.0:
            bank = greedy_coreset(bank, self.coreset_ratio)
        self.bank = bank.float()            # float32 : plus de conversion pendant la prédiction

    # ---------- k plus proches voisins dans la banque, par morceaux ----------
    def _knn(self, q, k=1):
        """q : (P, C). Renvoie distances (P, k) et indices (P, k) des k plus proches patchs de la banque."""
        best_d = best_i = None
        for i in range(0, len(self.bank), self.chunk):
            d = torch.cdist(q, self.bank[i:i + self.chunk])
            v, j = d.topk(min(k, d.shape[1]), dim=1, largest=False)
            j = j + i
            if best_d is not None:          # fusion avec les meilleurs des morceaux précédents
                v, j = torch.cat([best_d, v], 1), torch.cat([best_i, j], 1)
                v, o = v.topk(k, dim=1, largest=False)
                j = j.gather(1, o)
            best_d, best_i = v, j
        return best_d, best_i

    # ---------- équations 6 et 7 : score d'une image ----------
    def _score_one(self, q):
        """q : (h·w, C) les patchs d'une image. Renvoie (score, distances par patch)."""
        d, idx = self._knn(q, 1)
        d, idx = d[:, 0], idx[:, 0]         # distance de chaque patch à son plus proche voisin sain
        p = torch.argmax(d)                 # équation (6) : le patch le plus anormal
        s = d[p]
        if self.reweight:                   # équation (7) : moins de poids si m* est dans une zone dense de la banque
            m_star = self.bank[idx[p]][None]
            _, nb = self._knn(m_star, self.b)
            dist_nb = torch.cdist(q[p][None], self.bank[nb[0]])[0]
            s = (1 - torch.softmax(dist_nb, dim=0)[0]) * s
        return s, d

    @torch.no_grad()
    def predict_batch(self, imgs):
        """Un batch d'images déjà transformées -> (scores (B,), cartes (B, S, S))."""
        f = self._features(imgs)
        B, C, h, w = f.shape
        scores, grids = [], []
        for k in range(B):
            s, d = self._score_one(f[k].permute(1, 2, 0).reshape(-1, C).float())
            scores.append(s)
            grids.append(d.reshape(h, w))
        return torch.stack(scores), to_heatmap(torch.stack(grids), self.image_size, self.sigma)

    def predict(self, test_loader):
        scores, maps = [], []
        for imgs, *_ in test_loader:
            s, m = self.predict_batch(imgs)
            scores.append(s.cpu())
            maps.append(m.cpu())
        return torch.cat(scores).numpy(), torch.cat(maps)

    # ---------- sauvegarde pour l'API ----------
    def config(self):
        return {"image_size": self.image_size, "coreset_ratio": self.coreset_ratio, "num_neighbors": self.b,
                "reweight": self.reweight, "sigma": self.sigma, "smooth": self.smooth, "normalize": self.normalize}

    def save(self, path, **extra):
        """Sauvegarde la banque et la configuration (les poids de l'extracteur ne sont pas sauvegardés : ils sont figés)."""
        torch.save({"bank": self.bank.half().cpu(), "config": self.config(), **extra}, path)

    @classmethod
    def load(cls, path, extractor):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(extractor, **ckpt["config"])
        model.bank = ckpt["bank"].float().to(extractor.device)
        return model, ckpt


def few_shot_loader(train_loader, k, seed=0):
    """Loader avec seulement k images saines tirées au hasard (graine fixée pour la reproductibilité)."""
    ds = train_loader.dataset
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(ds), generator=g)[:k].tolist()
    return DataLoader(Subset(ds, idx), batch_size=train_loader.batch_size, shuffle=False)
