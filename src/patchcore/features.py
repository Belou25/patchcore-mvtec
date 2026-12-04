"""Extracteurs de features figés : WideResNet50 (ImageNet) et DINOv2.

Les deux renvoient un dict de cartes de features (B, C, h, w) et portent
leurs propres transformations d'image et de masque.
"""
import torch
import torch.nn as nn
from torchvision import transforms as T
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2
from torchvision.models.feature_extraction import create_feature_extractor

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _transforms(image_size):
    """Image : redimensionnée sans crop (un crop central coupait des défauts), puis normalisée ImageNet.
    Masque : interpolation NEAREST pour garder des valeurs 0 ou 1."""
    image_tf = T.Compose([T.Resize((image_size, image_size)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    mask_tf = T.Compose([T.Resize((image_size, image_size), interpolation=T.InterpolationMode.NEAREST), T.ToTensor()])
    return image_tf, mask_tf


class FeatureExtractor(nn.Module):
    """WideResNet50-2 figé : renvoie les cartes des couches demandées (par défaut layer2 et layer3)."""

    name = "wide_resnet50_2"

    def __init__(self, layers=("layer2", "layer3"), device="cuda", image_size=224, pretrained=True):
        super().__init__()
        weights = Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None
        self.body = create_feature_extractor(wide_resnet50_2(weights=weights), return_nodes=list(layers))
        self.body.eval().to(device)
        for p in self.body.parameters():
            p.requires_grad = False
        self.device = device
        self.image_size = image_size
        self.transform, self.mask_transform = _transforms(image_size)

    @torch.no_grad()
    def forward(self, x):
        return self.body(x.to(self.device))


class DinoV2Extractor(nn.Module):
    """DINOv2 figé : renvoie la grille des jetons de patch au format (B, C, h, w)."""

    def __init__(self, name="dinov2_vits14_reg", image_size=448, device="cuda"):
        super().__init__()
        assert image_size % 14 == 0, "la taille doit être un multiple de 14 (taille d'un patch)"
        self.name = name
        self.model = torch.hub.load("facebookresearch/dinov2", name).eval().to(device)
        for p in self.model.parameters():
            p.requires_grad = False
        self.patch = 14
        self.device = device
        self.image_size = image_size                           # 448 -> grille 32×32, 560 -> 40×40
        self.transform, self.mask_transform = _transforms(image_size)

    @torch.no_grad()
    def forward(self, x):
        x = x.to(self.device)
        tokens = self.model.forward_features(x)["x_norm_patchtokens"]   # (B, h*w, C), CLS et registres déjà retirés
        B, _, C = tokens.shape
        h, w = x.shape[-2] // self.patch, x.shape[-1] // self.patch
        return {"patch": tokens.permute(0, 2, 1).reshape(B, C, h, w)}


def build_extractor(backbone, image_size, device="cuda"):
    """Crée l'extracteur à partir de son nom : "wide_resnet50_2" ou un modèle DINOv2 ("dinov2_vits14_reg")."""
    if backbone.startswith("dinov2"):
        return DinoV2Extractor(name=backbone, image_size=image_size, device=device)
    if backbone == FeatureExtractor.name:
        return FeatureExtractor(device=device, image_size=image_size)
    raise ValueError(f"backbone inconnu : {backbone}")


def patchcore_settings(backbone):
    """Réglages PatchCore propres à chaque extracteur.
    ResNet : voisinage 3×3 et distance euclidienne, comme le papier.
    DINOv2 : pas de voisinage (l'attention donne déjà le contexte) et distance cosinus, comme AnomalyDINO."""
    if backbone.startswith("dinov2"):
        return {"smooth": False, "normalize": True}
    return {"smooth": True, "normalize": False}
