"""
Entraîne l'Agent Imagerie (ResNet18 pré-entraîné ImageNet, 6 sorties multi-label RSNA).

Durée indicative : ~20 min par époque sur 20 000 images avec le GPU T4 de Kaggle.

Usage :
  python training/train_rsna.py --data data/rsna_png --epochs 4
Sortie :
  models/rsna_resnet18.pt  → détecté automatiquement par agents/imaging_agent.py
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from training.model_inference import SUBTYPES, build_model

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# la métrique RSNA donne un poids double à la classe "any"
CLASS_WEIGHTS = torch.tensor([2.0, 1, 1, 1, 1, 1])


class RSNADataset(Dataset):
    def __init__(self, df, img_dir, train=True):
        self.df, self.img_dir, self.train = df.reset_index(drop=True), img_dir, train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        x = np.asarray(Image.open(os.path.join(self.img_dir, row.image_id + ".png")), dtype=np.float32) / 255
        if self.train:
            if np.random.rand() < 0.5:
                x = x[:, ::-1]  # symétrie gauche/droite
            if np.random.rand() < 0.5:  # léger décalage
                dy, dx = np.random.randint(-12, 13, 2)
                x = np.roll(x, (dy, dx), axis=(0, 1))
        x = (x - MEAN) / STD
        y = row[SUBTYPES].values.astype(np.float32)
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), torch.from_numpy(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/rsna_png")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default="models/rsna_resnet18.pt")
    ap.add_argument("--no_pretrained", action="store_true", help="pour un test hors ligne")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(os.path.join(args.data, "labels.csv"))
    val = df.sample(frac=0.15, random_state=0)
    train = df.drop(val.index)
    img_dir = os.path.join(args.data, "images")
    dl_tr = DataLoader(RSNADataset(train, img_dir, True), args.bs, shuffle=True, num_workers=2)
    dl_va = DataLoader(RSNADataset(val, img_dir, False), args.bs, num_workers=2)

    model = build_model(pretrained=not args.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * len(dl_tr))
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    w = CLASS_WEIGHTS.to(device)

    best = 1e9
    for ep in range(args.epochs):
        model.train()
        for step, (x, y) in enumerate(dl_tr):
            x, y = x.to(device), y.to(device)
            loss = (loss_fn(model(x), y) * w).sum(1).mean() / w.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if step % 50 == 0:
                print(f"époque {ep} pas {step}/{len(dl_tr)} perte {loss.item():.4f}")

        model.eval()
        probs, ys, vl = [], [], 0.0
        with torch.no_grad():
            for x, y in dl_va:
                x, y = x.to(device), y.to(device)
                out = model(x)
                vl += ((loss_fn(out, y) * w).sum(1).mean() / w.sum()).item() * len(x)
                probs.append(torch.sigmoid(out[:, 0]).cpu())
                ys.append(y[:, 0].cpu())
        vl /= len(val)
        p, t = torch.cat(probs).numpy(), torch.cat(ys).numpy()
        sens = ((p >= 0.5) & (t == 1)).sum() / max(1, (t == 1).sum())
        spec = ((p < 0.5) & (t == 0)).sum() / max(1, (t == 0).sum())
        try:
            from sklearn.metrics import roc_auc_score
            auc = f"{roc_auc_score(t, p):.3f}" if len(set(t)) > 1 else "n/a"
        except ImportError:
            auc = "n/a (installer scikit-learn)"
        print(f"== époque {ep} : perte val {vl:.4f} | AUC 'any' {auc} | "
              f"sensibilité {sens:.2%} | spécificité {spec:.2%}")
        if vl < best:
            best = vl
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            torch.save(model.state_dict(), args.out)
            print(f"   modèle sauvegardé → {args.out}")


if __name__ == "__main__":
    main()
