"""Resumo do cenário B (leave-one-attack-out) e degradação em relação ao A.

Uso:
    python src/collect_results.py && python src/summarize_B.py

Para cada método e ataque reservado X:
    APCER_A(X)  = APCER no ataque X quando ele foi visto no treino (cenário A)
    APCER_B(X)  = APCER no ataque X quando ele foi reservado (não visto)
    degradação  = APCER_B(X) - APCER_A(X)
Média e desvio padrão sobre as sementes.

Salva em results/tables/:
    B_apcer_reservado.csv   APCER no ataque reservado (método x ataque)
    B_degradacao.csv        degradação (método x ataque) e média por método
    B_resumo_metodos.csv    por método: APCER/BPCER gerais no B, pior caso, degradação média
"""
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"
ATTACKS = ["blur", "noise", "dilate", "print", "elastic"]


def fmt(mean, std):
    return mean.round(1).astype(str) + " ± " + std.round(1).astype(str)


def main():
    m = pd.read_csv(RESULTS / "metrics.csv")
    a = m[(m["scenario"] == "A") & m["attack"].isin(ATTACKS)]
    b = m[m["scenario"] == "B"]

    # APCER no ataque reservado, por semente
    b_held = b[b["attack"] == b["held_out"]][["method", "held_out", "seed", "apcer"]]
    b_held = b_held.rename(columns={"held_out": "attack", "apcer": "apcer_B"})
    a_same = a[["method", "attack", "seed", "apcer"]].rename(columns={"apcer": "apcer_A"})
    d = b_held.merge(a_same, on=["method", "attack", "seed"], how="left")
    d["degradacao"] = d["apcer_B"] - d["apcer_A"]
    for c in ["apcer_A", "apcer_B", "degradacao"]:
        d[c] *= 100  # em pontos percentuais

    g = d.groupby(["method", "attack"])
    tab = g[["apcer_A", "apcer_B", "degradacao"]].agg(["mean", "std"])
    out = RESULTS / "tables"
    out.mkdir(parents=True, exist_ok=True)

    held = tab["apcer_B"]["mean"].unstack()[ATTACKS]
    held["média"] = held.mean(axis=1)
    held.round(2).to_csv(out / "B_apcer_reservado.csv")

    deg = tab["degradacao"]["mean"].unstack()[ATTACKS]
    deg["média"] = deg.mean(axis=1)
    deg.round(2).to_csv(out / "B_degradacao.csv")

    # resumo geral por método (média sobre ataques reservados e sementes)
    allr = b[b["attack"] == "ALL"].groupby("method")[["apcer", "bpcer"]].agg(["mean", "std"]) * 100
    worst = b[b["attack"] == "WORST_CASE"].groupby("method")["apcer"].agg(["mean", "std"]) * 100
    # média sobre os 5 ataques dentro de cada semente; depois média/desvio entre sementes
    per_seed = d.groupby(["method", "seed"])[["apcer_B", "degradacao"]].mean().groupby("method")
    ps_mean, ps_std = per_seed.mean(), per_seed.std()
    res = pd.DataFrame({
        "APCER_B (%)": fmt(allr["apcer"]["mean"], allr["apcer"]["std"]),
        "BPCER_B (%)": fmt(allr["bpcer"]["mean"], allr["bpcer"]["std"]),
        "pior caso B (%)": fmt(worst["mean"], worst["std"]),
        "APCER reservado (%)": fmt(ps_mean["apcer_B"], ps_std["apcer_B"]),
        "degradação média (p.p.)": fmt(ps_mean["degradacao"], ps_std["degradacao"]),
    }).sort_values("degradação média (p.p.)", key=lambda s: s.str.split(" ").str[0].astype(float))
    res.to_csv(out / "B_resumo_metodos.csv")

    n_runs = b.groupby("method")["seed"].count() // (len(ATTACKS) + 2)
    print("execuções do cenário B por método:", n_runs.to_dict())
    print("\nAPCER (%) no ataque RESERVADO (média das sementes):")
    print(held.round(1).to_string())
    print("\nDegradação (p.p.) = APCER_B - APCER_A no mesmo ataque:")
    print(deg.round(1).to_string())
    print("\nResumo por método:")
    print(res.to_string())


if __name__ == "__main__":
    main()
