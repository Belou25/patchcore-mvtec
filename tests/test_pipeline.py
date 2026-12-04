"""Test de bout en bout sur un faux dataset au format MVTec AD, avec un ResNet aux poids aléatoires
(pas besoin du dataset ni des poids ImageNet). Lancement : pytest -q"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torchvision.models as tvm
from PIL import Image

import patchcore.features as features
from patchcore.data import get_data, get_loaders
from patchcore.evaluate import fa_table, gray_zone, pixel_auroc, report
from patchcore.methods import GlobalKNN, PatchCore, PatchKNN, few_shot_loader

ROOT_DIR = Path(__file__).resolve().parents[1]


def _random_wrn(weights=None):
    torch.manual_seed(0)
    return tvm.wide_resnet50_2(weights=None)


@pytest.fixture(autouse=True)
def no_imagenet_weights(monkeypatch):
    monkeypatch.setattr(features, "wide_resnet50_2", _random_wrn)


@pytest.fixture(scope="module")
def fake_mvtec(tmp_path_factory):
    rng = np.random.default_rng(0)
    root = tmp_path_factory.mktemp("mvtec")
    cat = root / "metal_nut"

    def make(defect):
        img = rng.normal(120, 10, (128, 128, 3)).clip(0, 255).astype(np.uint8)
        mask = np.zeros((128, 128), np.uint8)
        if defect:
            img[50:70, 50:70] = 255
            mask[50:70, 50:70] = 255
        return Image.fromarray(img), Image.fromarray(mask)

    for split, kind, n in [("train", "good", 6), ("test", "good", 3), ("test", "scratch", 3)]:
        (cat / split / kind).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            img, mask = make(kind != "good")
            img.save(cat / split / kind / f"{i:03d}.png")
            if kind != "good":
                (cat / "ground_truth" / kind).mkdir(parents=True, exist_ok=True)
                mask.save(cat / "ground_truth" / kind / f"{i:03d}_mask.png")
    return root


@pytest.fixture
def loaders(fake_mvtec):
    ext = features.FeatureExtractor(device="cpu", image_size=128)
    tr, te = get_loaders(get_data(fake_mvtec, "train"), get_data(fake_mvtec, "test"), "metal_nut",
                         ext.transform, ext.mask_transform, batch_size=4)
    return ext, tr, te


def test_data_index(fake_mvtec):
    train, test = get_data(fake_mvtec, "train"), get_data(fake_mvtec, "test")
    assert len(train) == 6 and all(r["label"] == 0 for r in train)
    assert len(test) == 6 and sum(r["label"] for r in test) == 3
    assert all(Path(r["mask"]).exists() for r in test if r["label"] == 1)


def test_methods_detect_synthetic_defect(loaders):
    ext, tr, te = loaders
    g = GlobalKNN(ext)
    g.fit(tr)
    assert report(g.predict(te), te)["global"] > 0.5
    for model in (PatchKNN(ext, image_size=128), PatchCore(ext, image_size=128, coreset_ratio=0.5)):
        model.fit(tr)
        scores, maps = model.predict(te)
        assert maps.shape == (6, 128, 128)
        assert report(scores, te)["global"] == 1.0
        assert pixel_auroc(maps, te) > 0.9


def test_patchcore_save_load_and_thresholds(loaders, tmp_path):
    ext, tr, te = loaders
    model = PatchCore(ext, image_size=128, coreset_ratio=1.0)
    model.fit(few_shot_loader(tr, 2))
    scores, _ = model.predict(te)
    y = np.array([r["label"] for r in te.dataset.data])
    t_low, t_high = gray_zone(scores, y)
    assert t_low <= t_high
    assert fa_table({"metal_nut": {"scores": scores, "records": te.dataset.data}}).shape[0] == 1
    model.save(tmp_path / "m.pt", backbone="wide_resnet50_2", category="metal_nut")
    reloaded, ckpt = PatchCore.load(tmp_path / "m.pt", ext)
    assert np.allclose(reloaded.predict(te)[0], scores, rtol=1e-2)


def test_export_script_api_and_app(fake_mvtec, tmp_path):
    """Export en sous-processus, puis API et interface sur le modèle exporté."""
    code = (
        "import torch, torchvision.models as tvm, patchcore.features as f\n"
        "def w(weights=None):\n    torch.manual_seed(0); return tvm.wide_resnet50_2(weights=None)\n"
        "f.wide_resnet50_2 = w\n"
        "import runpy, sys\n"
        f"sys.argv = ['export', '--jobs', 'wide_resnet50_2:128', '--categories', 'metal_nut', "
        f"'--root', r'{fake_mvtec}', '--out-dir', r'{tmp_path / 'models'}']\n"
        f"runpy.run_path(r'{ROOT_DIR / 'scripts' / 'export_models.py'}', run_name='__main__')\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
    family = tmp_path / "models" / "wide_resnet50_2_128"
    assert (family / "metal_nut.pt").exists() and (family / "summary.csv").exists()

    from fastapi.testclient import TestClient
    import importlib
    import os
    os.environ["MODELS_DIR"] = str(tmp_path / "models")
    sys.path.insert(0, str(ROOT_DIR))
    api = importlib.import_module("api.main")
    api = importlib.reload(api)
    client = TestClient(api.app)
    assert client.get("/models").json() == {"wide_resnet50_2_128": ["metal_nut"]}
    with open(fake_mvtec / "metal_nut" / "test" / "scratch" / "000.png", "rb") as f:
        r = client.post("/predict?model=wide_resnet50_2_128&category=metal_nut", files={"file": ("x.png", f, "image/png")})
    assert r.status_code == 200 and r.json()["decision"] in {"OK", "À REVOIR", "DÉFAUT"}

    from streamlit.testing.v1 import AppTest
    os.environ["MVTEC_ROOT"] = str(fake_mvtec)
    at = AppTest.from_file(str(ROOT_DIR / "app" / "streamlit_app.py"), default_timeout=120).run()
    assert not at.exception
    at.text_input[0].set_value(str(fake_mvtec)).run()        # dossier du dataset, saisi dans la barre latérale
    type_box = [s for s in at.selectbox if s.label.startswith("Type de pièce")][0]
    type_box.set_value("scratch").run()
    [c for c in at.checkbox if c.label == "000.png"][0].check().run()
    assert not at.exception
    assert any("DÉFAUT" in m.value or "À REVOIR" in m.value or "OK" in m.value for m in at.markdown)
