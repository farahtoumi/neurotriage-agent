"""
Génère un jeu de données de DÉMONSTRATION (synthétique) pour NeuroTriage Agent.

- Coupes de scanner cérébral simulées en unités Hounsfield (HU), 256x256.
- Comptes rendus cliniques fictifs (générés à partir de modèles).

Ces données ne sont PAS réelles : elles servent uniquement à faire tourner la démo
sans télécharger le dataset RSNA (≈ 450 Go). Pour les vraies images, voir training/.

Usage :  python data/generate_demo.py
"""
import json
import os
from datetime import datetime, timedelta

import numpy as np
from scipy.ndimage import gaussian_filter

OUT_DIR = os.path.join(os.path.dirname(__file__), "demo")
SIZE = 256
RNG = np.random.default_rng(2026)


# ---------------------------------------------------------------- fantôme de crâne
def head_phantom(rng):
    """Crâne + cerveau + ventricules, valeurs en HU."""
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    cy, cx = SIZE / 2 + rng.uniform(-4, 4), SIZE / 2 + rng.uniform(-4, 4)
    a, b = 92 + rng.uniform(-4, 4), 112 + rng.uniform(-4, 4)  # demi-axes (x, y)
    r = ((x - cx) / a) ** 2 + ((y - cy) / b) ** 2
    img = np.full((SIZE, SIZE), -1000.0)  # air
    img[r <= 1.12] = 40  # scalp
    img[r <= 1.06] = 1000  # os du crâne
    brain = r <= 0.92
    img[brain] = 33  # parenchyme
    # substance blanche un peu plus sombre au centre
    img[r <= 0.45] = 28
    # ventricules latéraux (LCR ~ 5 HU)
    for side in (-1, 1):
        rv = ((x - (cx + side * 14)) / 7) ** 2 + ((y - cy + 5) / 26) ** 2
        img[rv <= 1] = 6
    img = gaussian_filter(img, 0.8)
    return img, brain, (cy, cx, a, b)


def add_hemorrhage(img, brain, geom, rng, kind="intraparenchymal"):
    cy, cx, a, b = geom
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    if kind == "subdural":
        # croissant le long de la table interne, plus épais au centre
        side = rng.choice([-1, 1])
        shifted = ((x - cx + side * 13) / (a * 0.92)) ** 2 + ((y - cy) / (b * 0.92)) ** 2
        lesion = (shifted > 1) & (side * (x - cx) > 0) & (np.abs(y - cy) < b * 0.62)
    else:
        ly = cy + rng.uniform(-50, 50)
        lx = cx + rng.choice([-1, 1]) * rng.uniform(25, 55)
        rad = rng.uniform(9, 18)
        lesion = ((x - lx) ** 2 + (y - ly) ** 2) <= rad ** 2
    lesion &= brain
    img[lesion] = rng.uniform(62, 78)  # sang frais : 50-90 HU
    return lesion


def add_ischemia(img, brain, geom, rng, early=False):
    cy, cx, a, b = geom
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    side = rng.choice([-1, 1])
    ly, lx = cy + rng.uniform(-30, 20), cx + side * rng.uniform(35, 55)
    lesion = (((x - lx) / 22) ** 2 + ((y - ly) / 30) ** 2 <= 1) & brain
    # constituée : nette hypodensité ; précoce : perte de contraste discrète (~4 HU)
    img[lesion] = rng.uniform(28, 29.5) if early else rng.uniform(17, 21)
    return lesion


def finish(img, rng):
    img = gaussian_filter(img, 0.6)
    img = img + rng.normal(0, 3.0, img.shape)  # bruit quantique
    return img.astype(np.float32)


# ---------------------------------------------------------------- cas cliniques
# (pathologie, âge, sexe, minutes depuis début, symptômes, antécédents, GCS)
CASES = [
    ("normal", 34, "F", None, "céphalées chroniques habituelles, examen neurologique normal", "migraine", 15),
    ("normal", 58, "M", None, "vertiges positionnels, pas de déficit focal", "HTA", 15),
    ("hemorrhage_ip", 71, "M", 50, "hémiplégie gauche brutale, aphasie, vomissements", "HTA, traitement par AVK (warfarine)", 11),
    ("normal", 22, "M", 240, "traumatisme crânien léger sans perte de connaissance, examen normal", "aucun", 15),
    ("ischemia", 66, "F", 95, "déficit moteur droit, dysarthrie, paralysie faciale", "diabète, fibrillation auriculaire", 14),
    ("normal", 45, "F", None, "bilan de céphalées, examen neurologique normal", "aucun", 15),
    ("subdural", 82, "F", 600, "chute à domicile, confusion progressive, somnolence", "apixaban pour fibrillation auriculaire", 12),
    ("ischemia_early", 74, "M", 540, "faiblesse du bras gauche apparue au réveil, trouble du langage", "HTA, dyslipidémie, tabac", 15),
    ("normal", 39, "M", None, "contrôle post-opératoire, asymptomatique", "méningiome opéré", 15),
    ("hemorrhage_ip", 63, "F", 35, "céphalée brutale en coup de tonnerre, troubles de la conscience", "HTA non contrôlée", 7),
]

TEMPLATE = (
    "Patient{e} de {age} ans admis{e} aux urgences le {date}. "
    "Motif : {sympt}. {onset}"
    "Antécédents : {atcd}. "
    "Examen : score de Glasgow à {gcs}/15. "
    "Demande : scanner cérébral sans injection."
)


def onset_text(minutes, arrival):
    if minutes is None:
        return "Pas d'horaire de début précis, symptômes anciens. "
    start = arrival - timedelta(minutes=minutes)
    variants = [
        f"Début des symptômes à {start:%Hh%M}. ",
        f"Symptômes apparus il y a {minutes // 60}h{minutes % 60:02d}. " if minutes >= 60
        else f"Symptômes apparus il y a {minutes} minutes. ",
    ]
    return variants[minutes % 2]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = datetime(2026, 12, 9, 8, 0)
    meta = []
    for i, (patho, age, sex, onset, sympt, atcd, gcs) in enumerate(CASES):
        rng = np.random.default_rng(100 + i)
        img, brain, geom = head_phantom(rng)
        if patho == "hemorrhage_ip":
            add_hemorrhage(img, brain, geom, rng, "intraparenchymal")
        elif patho == "subdural":
            add_hemorrhage(img, brain, geom, rng, "subdural")
        elif patho.startswith("ischemia"):
            add_ischemia(img, brain, geom, rng, early=patho == "ischemia_early")
        img = finish(img, rng)
        pid = f"P{i + 1:03d}"
        np.save(os.path.join(OUT_DIR, f"{pid}.npy"), img)

        arrival = t0 + timedelta(minutes=11 * i)
        fem = sex == "F"
        report = TEMPLATE.format(
            e="e" if fem else "", age=age, date=f"{arrival:%d/%m/%Y à %Hh%M}",
            sympt=sympt, onset=onset_text(onset, arrival), atcd=atcd, gcs=gcs,
        )
        meta.append({
            "patient_id": pid,
            "arrival_time": arrival.isoformat(),
            "image_file": f"{pid}.npy",
            "report": report,
            "ground_truth": patho,  # pour évaluer la démo, jamais lu par les agents
        })
    with open(os.path.join(OUT_DIR, "cases.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"{len(meta)} cas générés dans {OUT_DIR}")


if __name__ == "__main__":
    main()
