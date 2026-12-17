"""
Inférence du modèle CNN RSNA + Grad-CAM, au format attendu par l'Agent Imagerie.
"""
import numpy as np
import torch
import torch.nn as nn
import torchvision

from agents.imaging_agent import ImagingFinding, _lobe, _side
from training.prepare_rsna import hu_to_rgb

SUBTYPES = ["any", "epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]
SUBTYPE_FR = {"epidural": "extradurale", "intraparenchymal": "intraparenchymateuse",
              "intraventricular": "intraventriculaire", "subarachnoid": "sous-arachnoïdienne",
              "subdural": "sous-durale"}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def build_model(pretrained=True):
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = torchvision.models.resnet18(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, len(SUBTYPES))
    return m


def load_model(path):
    m = build_model(pretrained=False)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.eval()


def gradcam(model, x, class_idx=0):
    """Grad-CAM sur le dernier bloc convolutif (layer4)."""
    feats, grads = {}, {}
    h1 = model.layer4.register_forward_hook(lambda m, i, o: feats.__setitem__("v", o))
    h2 = model.layer4.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("v", go[0]))
    try:
        out = model(x)
        model.zero_grad()
        out[0, class_idx].backward()
        w = grads["v"].mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * feats["v"]).sum(1, keepdim=True))
        cam = nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().numpy()
        return torch.sigmoid(out[0]).detach().numpy(), cam / (cam.max() + 1e-8)
    finally:
        h1.remove()
        h2.remove()


def predict(model, hu: np.ndarray) -> ImagingFinding:
    rgb = hu_to_rgb(hu, size=256).astype(np.float32) / 255
    x = ((torch.from_numpy(rgb.transpose(2, 0, 1)) - MEAN) / STD).unsqueeze(0)
    probs, cam = gradcam(model, x, 0)

    from PIL import Image
    cam = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize(hu.shape[::-1])) / 255.0
    p_any = float(probs[0])
    if p_any < 0.5:
        return ImagingFinding("none", round(p_any, 2), anomaly_map=np.zeros_like(cam), engine="cnn")

    sub = SUBTYPES[1 + int(np.argmax(probs[1:]))]
    brain = (hu > -20) & (hu < 120)
    ys, xs = np.nonzero(brain)
    cy, cx = np.unravel_index(np.argmax(cam), cam.shape)
    return ImagingFinding(
        "hemorrhage", round(p_any, 2),
        location=f"hémisphère {_side(cx, xs.mean())}, région {_lobe(cy, ys.min(), ys.max())}",
        area_cm2=0.0,  # Grad-CAM localise mais ne segmente pas : pas de surface fiable
        subtype=SUBTYPE_FR[sub], anomaly_map=cam.astype(np.float32), engine="cnn",
    )
