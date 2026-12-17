"""
Agent Imagerie : détecte et localise les anomalies sur une coupe de scanner cérébral.

Deux moteurs :
  1. "cnn"  : modèle ResNet entraîné sur RSNA (training/train_rsna.py) + Grad-CAM.
              Utilisé automatiquement si models/rsna_resnet18.pt existe et que torch est installé.
  2. "rules": détecteur par densité (unités Hounsfield), sans apprentissage.
              Utilisé pour la démo. Il repose sur un fait radiologique simple :
              le sang frais est hyperdense (50-90 HU), l'ischémie est hypodense (< 25 HU).
"""
import os
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "rsna_resnet18.pt")

# Convention radiologique : la gauche de l'image = la DROITE du patient.
def _side(cx_lesion, cx_brain):
    return "droit" if cx_lesion < cx_brain else "gauche"


def _lobe(cy_lesion, y_min, y_max):
    rel = (cy_lesion - y_min) / max(1, (y_max - y_min))
    if rel < 0.38:
        return "frontale"
    if rel < 0.68:
        return "pariéto-temporale"
    return "occipitale"


@dataclass
class ImagingFinding:
    finding: str                 # "hemorrhage", "ischemia", "none"
    probability: float           # 0..1
    location: str = ""
    area_cm2: float = 0.0  # surface sur la coupe
    subtype: str = ""
    anomaly_map: np.ndarray = field(default=None, repr=False)
    engine: str = "rules"

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if k != "anomaly_map"}


class ImagingAgent:
    name = "Agent Imagerie"
    PIXEL_CM2 = (0.8 * 0.8) / 100  # 0.8 mm/pixel → surface en cm² par pixel

    def __init__(self):
        self.engine = "rules"
        self.model = None
        if os.path.exists(MODEL_PATH):
            try:
                from training.model_inference import load_model  # noqa
                self.model = load_model(MODEL_PATH)
                self.engine = "cnn"
            except Exception as e:  # torch absent ou poids invalides
                print(f"[ImagingAgent] modèle CNN non chargé ({e}), moteur 'rules' utilisé")

    # ------------------------------------------------------------------ public
    def analyze(self, hu: np.ndarray) -> ImagingFinding:
        if self.engine == "cnn":
            from training.model_inference import predict
            return predict(self.model, hu)
        return self._rules(hu)

    # ------------------------------------------------------------------ moteur règles
    def _rules(self, hu: np.ndarray) -> ImagingFinding:
        # 1. masque du cerveau : intérieur du crâne, tissus mous
        bone = hu > 300
        inside = ndimage.binary_fill_holes(ndimage.binary_closing(bone, iterations=3))
        brain = inside & ~ndimage.binary_dilation(bone, iterations=3) & (hu > -20) & (hu < 120)
        brain = ndimage.binary_erosion(brain, iterations=2)
        if brain.sum() < 500:
            return ImagingFinding("none", 0.0, anomaly_map=np.zeros_like(hu))
        ys, xs = np.nonzero(brain)
        cx_brain, y_min, y_max = xs.mean(), ys.min(), ys.max()

        smooth = ndimage.gaussian_filter(hu, 2.0)
        baseline = np.median(smooth[brain])

        # 2. hyperdensité (sang)
        hyper = brain & (smooth > baseline + 18) & (smooth < 100)
        hyper = ndimage.binary_opening(hyper, iterations=1)
        # 3. hypodensité (ischémie) : on compare chaque point à son symétrique dans
        #    l'hémisphère opposé, comme le fait le radiologue (recherche d'asymétrie).
        yy, xx = np.indices(hu.shape)
        mirror_x = np.clip(np.round(2 * cx_brain - xx), 0, hu.shape[1] - 1).astype(int)
        mirrored = smooth[yy, mirror_x]
        asym = mirrored - smooth  # > 0 : plus sombre que le côté opposé
        hypo = brain & brain[yy, mirror_x] & (asym > 7) & (smooth > 12)  # LCR exclu
        hypo = ndimage.binary_opening(hypo, iterations=3)

        anomaly = np.zeros_like(hu, dtype=np.float32)
        anomaly[brain] = np.clip((smooth[brain] - baseline) / 35, 0, 1)
        hypo_score = np.zeros_like(anomaly)
        hypo_score[brain] = np.clip((asym[brain] - 3) / 12, 0, 1)
        hypo_score[smooth < 12] = 0

        lab, n = ndimage.label(hyper)
        if n:
            sizes = ndimage.sum(hyper, lab, range(1, n + 1))
            k = int(np.argmax(sizes)) + 1
            if sizes[k - 1] > 60:
                comp = lab == k
                cy, cx = ndimage.center_of_mass(comp)
                excess = float(np.mean(smooth[comp]) - baseline)
                prob = float(np.clip(0.55 + excess / 80 + sizes[k - 1] / 3000, 0, 0.99))
                # forme en croissant au contact du crâne → sous-durale
                # au contact du bord du cerveau (table interne) sur une grande longueur → sous-durale
                dist_edge = ndimage.distance_transform_edt(brain)
                contact = float(np.mean(dist_edge[comp] <= 3))
                subtype = "sous-durale" if contact > 0.08 else "intraparenchymateuse"
                return ImagingFinding(
                    "hemorrhage", round(prob, 2),
                    location=f"hémisphère {_side(cx, cx_brain)}, région {_lobe(cy, y_min, y_max)}",
                    area_cm2=round(float(sizes[k - 1]) * self.PIXEL_CM2, 1),
                    subtype=subtype,
                    anomaly_map=ndimage.gaussian_filter(anomaly * hyper.astype(float) + 0.15 * anomaly, 3),
                )

        lab, n = ndimage.label(hypo)
        if n:
            sizes = ndimage.sum(hypo, lab, range(1, n + 1))
            k = int(np.argmax(sizes)) + 1
            if sizes[k - 1] > 250:
                comp = lab == k
                cy, cx = ndimage.center_of_mass(comp)
                prob = float(np.clip(0.45 + sizes[k - 1] / 4000, 0, 0.9))
                return ImagingFinding(
                    "ischemia", round(prob, 2),
                    location=f"hémisphère {_side(cx, cx_brain)}, région {_lobe(cy, y_min, y_max)}",
                    area_cm2=round(float(sizes[k - 1]) * self.PIXEL_CM2, 1),
                    subtype="hypodensité évocatrice d'ischémie",
                    anomaly_map=ndimage.gaussian_filter(hypo_score * comp, 3),
                )

        return ImagingFinding("none", 0.05, anomaly_map=np.zeros_like(anomaly))
