"""Junta os resultados de cada execução em tabelas únicas.

Uso:
    python src/collect_results.py

Lê results/metrics/*.csv e results/timings/*.csv (um arquivo por execução,
escritos pelos scripts de treino) e grava results/metrics.csv e results/timings.csv.
"""
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"
KEYS = ["method", "scenario", "held_out", "seed"]


def collect(kind):
    files = sorted((RESULTS / kind).glob("*.csv"))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.sort_values(KEYS, kind="stable").reset_index(drop=True)
    df.to_csv(RESULTS / f"{kind}.csv", index=False)
    print(f"{kind}: {len(files)} execuções -> results/{kind}.csv")
    return df


if __name__ == "__main__":
    collect("metrics")
    collect("timings")
