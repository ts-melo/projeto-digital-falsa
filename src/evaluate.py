"""Avaliação independente do modelo.

Entrada: CSV de scores com colunas: path, split, label, attack, score
  (label: 0 = legítimo, 1 = ataque; score ALTO = mais provável ataque)
  Os scripts de treino devem salvar scores de val e test.

Uso:
    python src/evaluate.py scores.csv --method lbp_svm --scenario A --seed 0
    python src/evaluate.py scores.csv --method cnn --scenario B --held_out blur --seed 0

Acrescenta linhas em results/metrics.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def threshold_at_bpcer(live_scores, target_bpcer=0.05):
    """Maior limiar tal que BPCER <= alvo nos legítimos de validação."""
    return float(np.quantile(live_scores, 1 - target_bpcer))


def predict(scores, thr):
    return (scores > thr).astype(int)  # 1 = ataque


def apcer(y, pred):
    a = y == 1
    return float(((pred == 0) & a).sum() / a.sum()) if a.any() else float("nan")


def bpcer(y, pred):
    l = y == 0
    return float(((pred == 1) & l).sum() / l.sum()) if l.any() else float("nan")


def evaluate(scores_df, method, scenario, seed, held_out=None, target=0.05):
    val = scores_df[scores_df["split"] == "val"]
    test = scores_df[scores_df["split"] == "test"]
    if scenario == "B":  # limiar só com ataques vistos
        val = val[val["attack"] != held_out]
    if scenario == "S":  # treino com um único ataque (held_out = ataque de treino)
        val = val[val["attack"].isin(["live", held_out])]
    thr = threshold_at_bpcer(val.loc[val["label"] == 0, "score"].values, target)

    y, s = test["label"].values, test["score"].values
    pred = predict(s, thr)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    base = dict(method=method, scenario=scenario, held_out=held_out, seed=seed,
                target_bpcer=target, threshold=thr)
    rows = [dict(base, attack="ALL", apcer=apcer(y, pred), bpcer=bpcer(y, pred),
                 accuracy=accuracy_score(y, pred), f1=f1_score(y, pred),
                 tn=tn, fp=fp, fn=fn, tp=tp)]

    live = test[test["label"] == 0]
    per_attack = {}
    for atk in sorted(test.loc[test["label"] == 1, "attack"].unique()):
        sub = pd.concat([live, test[test["attack"] == atk]])
        p = predict(sub["score"].values, thr)
        per_attack[atk] = apcer(sub["label"].values, p)
        rows.append(dict(base, attack=atk, apcer=per_attack[atk]))
    # pior caso (ISO/IEC 30107-3): maior APCER entre as espécies de ataque
    rows.append(dict(base, attack="WORST_CASE", apcer=max(per_attack.values())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("--method", required=True)
    ap.add_argument("--scenario", choices=["A", "B", "S", "SEV"], required=True)
    ap.add_argument("--held_out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target_bpcer", type=float, default=0.05)
    ap.add_argument("--out", default="results/metrics.csv")
    a = ap.parse_args()

    res = evaluate(pd.read_csv(a.scores), a.method, a.scenario, a.seed,
                   a.held_out, a.target_bpcer)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, mode="a", header=not out.exists(), index=False)
    print(res[["attack", "apcer", "bpcer", "accuracy", "f1"]].to_string(index=False))
