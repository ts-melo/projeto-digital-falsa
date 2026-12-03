"""Controle de atalho: dá para separar legítimas de ataques olhando SÓ a borda?

Treina uma Regressão Logística com estatísticas (média, desvio, histograma de
16 bins) apenas do anel externo de W pixels da imagem e mede a AUC no teste.
AUC perto de 0,5 = a borda não carrega informação (bom).
AUC perto de 1   = existe atalho na borda (os resultados ficariam inflados).

Uso:
    python src/check_border.py --seeds 0 1 2 --widths 4 8

Salva results/border_check.csv.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
ATTACKS = ["blur", "noise", "dilate", "print", "elastic"]


def ring_feats(img, w):
    mask = np.ones_like(img, bool)
    mask[w:-w, w:-w] = False
    r = img[mask]
    hist, _ = np.histogram(r, 16, (0, 1))
    return np.r_[r.mean(), r.std(), hist / r.size]


def run(seed, w):
    d = ROOT / "data" / f"processed_s{seed}"
    meta = pd.read_csv(d / "metadata.csv")
    X = np.stack([ring_feats(cv2.imread(str(d / p), 0).astype(np.float32) / 255, w)
                  for p in meta["path"]])
    y = meta["label"].values
    tr, te = (meta["split"] == "train").values, (meta["split"] == "test").values
    clf = make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=5000, class_weight="balanced")).fit(X[tr], y[tr])
    rows = [dict(seed=seed, width=w, attack="ALL",
                 auc=roc_auc_score(y[te], clf.decision_function(X[te])))]
    for a in ATTACKS:
        k = te & meta["attack"].isin(["live", a]).values
        rows.append(dict(seed=seed, width=w, attack=a,
                         auc=roc_auc_score(y[k], clf.decision_function(X[k]))))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--widths", type=int, nargs="+", default=[4, 8])
    a = ap.parse_args()
    df = pd.DataFrame([r for s in a.seeds for w in a.widths for r in run(s, w)])
    df.to_csv(ROOT / "results" / "border_check.csv", index=False)
    print(df.pivot_table(index=["width", "attack"], columns="seed", values="auc").round(3).to_string())
