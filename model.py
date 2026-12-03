from torchvision.models import wide_resnet50_2, Wide_ResNet50_2_Weights
import torch.nn as nn
from torchvision.models.feature_extraction import create_feature_extractor
import torch
from torchvision import transforms as T


class FeatureExtractor(nn.Module):
    def __init__(self, layers = ["layer2", "layer3"], device="cuda", image_size=224):
        super().__init__()
        net = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        self.body = create_feature_extractor(net, return_nodes= layers)
        self.body.eval().to(device)
        self.device = device
        for p in self.body.parameters():
            p.requieres_grad = False

        self.transform = T.Compose([T.Resize((image_size, image_size)), T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        self.mask_transform = T.Compose([T.Resize((image_size, image_size), interpolation = T.InterpolationMode.NEAREST), T.ToTensor()]) #Interpolation NEAREST permet de conserver des valeurs 0 ou 1

    @torch.no_grad()
    def forward(self,x):
        return self.body(x.to(self.device))

class DinoV2Extractor(nn.Module):
    """DINOv2 figé : renvoie la grille des jetons de patch au format (B, C, h, w)."""

    def __init__(self, name="dinov2_vits14_reg", image_size=448, device="cuda"):
        super().__init__()
        self.model = torch.hub.load("facebookresearch/dinov2", name).eval().to(device)
        for p in self.model.parameters():
            p.requires_grad = False
        self.patch = 14
        self.device = device
        self.image_size = image_size                          # multiple de 14 : 224 -> 16×16, 448 -> 32×32
        self.transform = T.Compose([T.Resize((image_size, image_size)), T.ToTensor(),
                                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        self.mask_transform = T.Compose([T.Resize((image_size, image_size),
                                                  interpolation=T.InterpolationMode.NEAREST), T.ToTensor()])

    @torch.no_grad()
    def forward(self, x):
        x = x.to(self.device)
        tokens = self.model.forward_features(x)["x_norm_patchtokens"]   # (B, h*w, C), CLS et registres déjà retirés
        B, N, C = tokens.shape
        h, w = x.shape[-2] // self.patch, x.shape[-1] // self.patch
        return {"patch": tokens.permute(0, 2, 1).reshape(B, C, h, w)}
