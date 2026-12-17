"""
Prépare les données RSNA Intracranial Hemorrhage Detection pour l'entraînement.

Source : https://www.kaggle.com/competitions/rsna-intracranial-hemorrhage-detection
Conseil : travaillez DIRECTEMENT dans un notebook Kaggle (GPU gratuit, données déjà
attachées), le dataset complet fait ~450 Go.

Ce script :
  1. lit le fichier de labels (stage_2_train.csv) et le met en forme 1 ligne = 1 coupe ;
  2. tire un sous-ensemble équilibré (par défaut 20 000 coupes, 50 % avec hémorragie) ;
  3. convertit chaque DICOM en PNG 256x256 à 3 fenêtres (cerveau, sous-durale, os),
     la représentation standard des meilleures solutions de la compétition.

Usage :
  python training/prepare_rsna.py --dicom_dir /kaggle/input/rsna-intracranial-hemorrhage-detection/rsna-intracranial-hemorrhage-detection/stage_2_train \
      --labels /kaggle/input/rsna-intracranial-hemorrhage-detection/rsna-intracranial-hemorrhage-detection/stage_2_train.csv \
      --out data/rsna_png --n 20000
"""
import argparse
import os

import numpy as np
import pandas as pd

SUBTYPES = ["any", "epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]
# (centre, largeur) des fenêtres → 3 canaux RGB
WINDOWS = [(40, 80), (80, 200), (600, 2800)]


def dicom_to_hu(ds) -> np.ndarray:
    img = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1))
    intercept = float(getattr(ds, "RescaleIntercept", -1024))
    # correction connue de certains fichiers RSNA mal encodés
    if getattr(ds, "BitsStored", 16) == 12 and getattr(ds, "PixelRepresentation", 0) == 0 and intercept > -100:
        img[img >= 2048] -= 4096
        intercept = -1024
    return img * slope + intercept


def window(hu, c, w):
    lo, hi = c - w / 2, c + w / 2
    return np.clip((hu - lo) / (hi - lo), 0, 1)


def hu_to_rgb(hu: np.ndarray, size=256) -> np.ndarray:
    from PIL import Image
    chans = [window(hu, c, w) for c, w in WINDOWS]
    rgb = (np.stack(chans, -1) * 255).astype(np.uint8)
    return np.array(Image.fromarray(rgb).resize((size, size), Image.BILINEAR))


def load_labels(path):
    df = pd.read_csv(path)
    df[["ID", "img", "subtype"]] = df["ID"].str.rsplit("_", n=2, expand=True)
    df["image_id"] = "ID_" + df["img"]
    df = df.drop_duplicates(["image_id", "subtype"])
    return df.pivot(index="image_id", columns="subtype", values="Label")[SUBTYPES].reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dicom_dir", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default="data/rsna_png")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import pydicom
    from PIL import Image

    labels = load_labels(args.labels)
    pos = labels[labels["any"] == 1].sample(n=min(args.n // 2, (labels["any"] == 1).sum()), random_state=args.seed)
    neg = labels[labels["any"] == 0].sample(n=args.n - len(pos), random_state=args.seed)
    subset = pd.concat([pos, neg]).sample(frac=1, random_state=args.seed)

    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    kept = []
    for i, row in enumerate(subset.itertuples(index=False)):
        try:
            ds = pydicom.dcmread(os.path.join(args.dicom_dir, row.image_id + ".dcm"))
            rgb = hu_to_rgb(dicom_to_hu(ds))
            Image.fromarray(rgb).save(os.path.join(args.out, "images", row.image_id + ".png"))
            kept.append(row)
        except Exception as e:  # quelques fichiers RSNA sont corrompus
            print(f"ignoré {row.image_id}: {e}")
        if i % 1000 == 0:
            print(f"{i}/{len(subset)}")
    pd.DataFrame(kept).to_csv(os.path.join(args.out, "labels.csv"), index=False)
    print(f"{len(kept)} images prêtes dans {args.out}")


if __name__ == "__main__":
    main()
