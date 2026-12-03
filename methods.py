import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, Subset

class GlobalKNN():
    def __init__(self, extractor, layers):
        self.extractor = extractor
        self.layers = layers
        self.bank = None
        
    def embed(self, loader):
        vecs = []
        for imgs, _, _ in loader : 
            out = self.extractor(imgs)
            v = torch.cat([out[l].mean(dim=(2,3)) for l in self.layers], dim=1)
            vecs.append(v)
        return torch.cat(vecs)
    
    def fit(self, train_loader):
        self.bank = self.embed(train_loader)

    def predict(self, test_loader):
        q = self.embed(test_loader)
        d = torch.cdist(q, self.bank)
        return d.min(dim=1).values.cpu().numpy()

class PatchKNN():
    def __init__(self, extractor):
        self.extractor = extractor
        self.bank = None

    def embed(self, loader) : 
        feats = []
        for imgs, _, _ in loader : 
            out = self.extractor(imgs)
            l2 = F.avg_pool2d(out["layer2"], kernel_size=3, stride=1, padding=1)
            l3 = F.avg_pool2d(out["layer3"], kernel_size=3, stride=1, padding=1)
            l3 = F.interpolate(l3, size=l2.shape[-2:], mode="bilinear", align_corners=False)
            feat = torch.cat([l2, l3], dim=1)
            feats.append(feat)
        return torch.cat(feats)

    def fit(self, train_loader):
        feats = self.embed(train_loader)
        feats = feats.permute(0,2,3,1)
        self.bank = feats.reshape(-1, feats.shape[-1]) #(N_patch, C)
            
    def predict(self, test_loader) : 
        feat = self.embed(test_loader) #(N, C, W, L)
        N, C, H, W = feat.shape
        maps = []
        for i in range(N) :
            q = feat[i].permute(1,2,0).reshape(-1, C)
            d = torch.cdist(q, self.bank).min(dim=1).values   
            maps.append(d.reshape(H,W))
        maps = torch.stack(maps) # On ajoute une dimension

        scores = maps.flatten(1).max(dim=1).values # Le score correpond à la valeur max des distances d'une image

        maps = F.interpolate(maps.unsqueeze(1), (224,224), mode='bilinear', align_corners=False)
        maps = TF.gaussian_blur(maps, kernel_size=33, sigma=4).squeeze(1)

        return scores.cpu().numpy(), maps.cpu()

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF


def greedy_coreset(bank, ratio=0.1, proj_dim=128, chunk=100_000):
    """Section 3.2 : k-center glouton sur une projection aléatoire (Johnson-Lindenstrauss)."""
    n_keep = max(1, int(ratio * len(bank)))
    W = torch.randn(bank.shape[1], proj_dim, device=bank.device)
    proj = torch.cat([bank[i:i + chunk].float() @ W for i in range(0, len(bank), chunk)])  # (M, 128)
    idx = [torch.randint(len(bank), (1,)).item()]
    min_d = torch.cdist(proj, proj[idx]).squeeze(1)
    for _ in range(n_keep - 1):
        i = torch.argmax(min_d).item()                        # le patch le plus mal couvert
        idx.append(i)
        min_d = torch.minimum(min_d, torch.cdist(proj, proj[i:i + 1]).squeeze(1))
    return bank[idx]


def greedy_coreset(bank, ratio=0.1, proj_dim=128, chunk=100_000):
    """Section 3.2 : sous-ensemble qui couvre au mieux la banque (k-center glouton).
    La sélection se fait sur une projection aléatoire (Johnson-Lindenstrauss),
    puis on garde les vecteurs complets des patchs choisis."""
    n_keep = max(1, int(ratio * len(bank)))
    W = torch.randn(bank.shape[1], proj_dim, device=bank.device)
    proj = torch.cat([bank[i:i + chunk].float() @ W for i in range(0, len(bank), chunk)])  # (M, 128)

    idx = [torch.randint(len(bank), (1,)).item()]
    min_d = torch.cdist(proj, proj[idx]).squeeze(1)           # distance de chaque patch au coreset
    for _ in range(n_keep - 1):
        i = torch.argmax(min_d).item()                        # le patch le plus mal couvert
        idx.append(i)
        min_d = torch.minimum(min_d, torch.cdist(proj, proj[i:i + 1]).squeeze(1))
    return bank[idx]


class PatchCore:
    def __init__(self, extractor, image_size=224, coreset_ratio=0.1, num_neighbors=9,
                 reweight=True, chunk=50_000, sigma=4, smooth=True, normalize=False):
        self.extractor = extractor
        self.smooth = smooth                # voisinage 3×3 (section 3.1)
        self.normalize = normalize          # True : vecteurs normés -> distance équivalente au cosinus
        self.image_size = image_size        # taille des cartes en sortie (= taille d'entrée du réseau)
        self.coreset_ratio = coreset_ratio  # 1.0 = banque complète
        self.b = num_neighbors              # b de l'équation (7)
        self.reweight = reweight
        self.chunk = chunk                  # taille des morceaux de banque pour la recherche
        self.sigma = sigma
        self.bank = None

    # ---------- section 3.1 : locally aware patch features ----------
    def _features(self, imgs):
        out = self.extractor(imgs)
        if "patch" in out:                                    # ViT (DINO) : une seule grille de jetons
            f = out["patch"]                                  # (B, 384, h, w)
            if self.smooth:
                f = F.avg_pool2d(f, kernel_size=3, stride=1, padding=1)
        else:                                                 # ResNet : layer2 + layer3
            l2, l3 = out["layer2"], out["layer3"]
            if self.smooth:
                l2 = F.avg_pool2d(l2, kernel_size=3, stride=1, padding=1)
                l3 = F.avg_pool2d(l3, kernel_size=3, stride=1, padding=1)
            l3 = F.interpolate(l3, size=l2.shape[-2:], mode="bilinear", align_corners=False)
            f = torch.cat([l2, l3], dim=1)                    # (B, 1536, h, w)
        if self.normalize:
            f = F.normalize(f, dim=1)                         # norme 1 par patch
        return f

    # ---------- banque de mémoire + coreset (section 3.2) ----------
    @torch.no_grad()
    def fit(self, train_loader):
        bank = []
        for imgs, *_ in train_loader:                         # batch par batch : pas de gros tenseur intermédiaire
            f = self._features(imgs)
            bank.append(f.permute(0, 2, 3, 1).reshape(-1, f.shape[1]).half())
        bank = torch.cat(bank)                                # (N_images × h × w, C), float16
        if self.coreset_ratio < 1.0:
            bank = greedy_coreset(bank, self.coreset_ratio)
        self.bank = bank.float()                              # float32 : plus de conversion pendant predict

    # ---------- k plus proches voisins dans la banque, par morceaux ----------
    def _knn(self, q, k=1):
        """q : (P, C) float32. Renvoie distances (P, k) et indices (P, k) des k plus proches dans la banque."""
        best_d = best_i = None
        for i in range(0, len(self.bank), self.chunk):
            d = torch.cdist(q, self.bank[i:i + self.chunk])
            v, j = d.topk(min(k, d.shape[1]), dim=1, largest=False)
            j = j + i
            if best_d is not None:                            # fusion avec les meilleurs des morceaux précédents
                v, j = torch.cat([best_d, v], 1), torch.cat([best_i, j], 1)
                v, o = v.topk(k, dim=1, largest=False)
                j = j.gather(1, o)
            best_d, best_i = v, j
        return best_d, best_i

    # ---------- score (équations 6 et 7) et carte ----------
    @torch.no_grad()
    def predict(self, test_loader):
        scores, maps = [], []
        for imgs, *_ in test_loader:
            f = self._features(imgs)
            B, C, h, w = f.shape
            for k in range(B):
                q = f[k].permute(1, 2, 0).reshape(-1, C).float()     # (h*w, 1536) : les patchs de l'image
                d, idx = self._knn(q, 1)
                d, idx = d[:, 0], idx[:, 0]                           # distance au plus proche, par patch
                maps.append(d.reshape(h, w))

                p = torch.argmax(d)                                   # équation (6) : le patch le plus anormal
                s = d[p]
                if self.reweight:                                     # équation (7)
                    m_star = self.bank[idx[p]][None]          # son plus proche voisin m*
                    _, nb = self._knn(m_star, self.b)                 # les b voisins de m* (m* inclus)
                    dist_nb = torch.cdist(q[p][None], self.bank[nb[0]])[0]
                    s = (1 - torch.softmax(dist_nb, dim=0)[0]) * s
                scores.append(s)

        scores = torch.stack(scores)
        maps = torch.stack(maps).unsqueeze(1)                         # (N, 1, h, w)
        maps = F.interpolate(maps, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        maps = TF.gaussian_blur(maps, kernel_size=33, sigma=self.sigma).squeeze(1)
        return scores.cpu().numpy(), maps.cpu()


def few_shot_loader(train_loader, k, seed=0):
    """Loader avec seulement k images saines tirées au hasard (graine fixée pour la reproductibilité)."""
    ds = train_loader.dataset
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(ds), generator=g)[:k].tolist()
    return DataLoader(Subset(ds, idx), batch_size=train_loader.batch_size, shuffle=False)
