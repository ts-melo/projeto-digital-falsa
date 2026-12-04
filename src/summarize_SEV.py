"""Severidade (E4): APCER x intensidade do ataque no teste, por método.

Uso:
    python src/collect_results.py && python src/summarize_SEV.py

O modelo é o do cenário A (treinado com ataques na intensidade "medio" = x1) e o
limiar vem da validação (BPCER 5%). Só os ataques do TESTE mudam de intensidade;
as legítimas do teste são as mesmas em todos os níveis.

Salva:
    results/tables/SEV_apcer_geral.csv        método x nível, APCER (%) média ± desvio (sementes)
    results/tables/SEV_apcer_por_ataque.csv   método x ataque x nível, APCER (%) médio
    results/figures/SEV_curvas.png            curvas APCER x severidade (geral e por ataque)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from prepare_data import ATTACKS, SEVERITY

RESULTS = Path(__file__).resolve().parent.parent / "results"
ORDEM = ["lbp_svm", "lbp_rf", "hog_svm", "gabor_svm", "baseline_pixel"]
NOMES = {"lbp_svm": "LBP + SVM", "lbp_rf": "LBP + RF", "hog_svm": "HOG + SVM",
         "gabor_svm": "Gabor + SVM", "baseline_pixel": "Baseline (pixel)"}
# paleta categórica validada (daltonismo); marcadores diferentes como 2ª codificação
CORES = dict(zip(ORDEM, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
MARCAS = dict(zip(ORDEM, ["o", "s", "^", "D", "v"]))
TEXTO, TEXTO2, GRADE = "#1a1a1a", "#6b6b6b", "#e6e6e6"


def main():
    m = pd.read_csv(RESULTS / "metrics.csv")
    s = m[m["scenario"] == "SEV"].copy()
    s["apcer"] *= 100
    s["fator"] = s["held_out"].map(SEVERITY)
    niveis = list(SEVERITY)
    metodos = [x for x in ORDEM if x in s["method"].unique()]
    (RESULTS / "tables").mkdir(parents=True, exist_ok=True)

    g = s[s["attack"] == "ALL"].groupby(["method", "held_out"])["apcer"].agg(["mean", "std"])
    geral = (g["mean"].round(1).astype(str) + " ± " + g["std"].round(1).astype(str)).unstack()
    geral = geral.reindex(index=metodos, columns=niveis)
    geral.to_csv(RESULTS / "tables" / "SEV_apcer_geral.csv")
    bp = s[s["attack"] == "ALL"].groupby("method")["bpcer"].mean() * 100

    por = s[s["attack"].isin(ATTACKS)].pivot_table(
        index=["method", "attack"], columns="held_out", values="apcer", aggfunc="mean")
    por = por.reindex(columns=niveis).round(1)
    por.to_csv(RESULTS / "tables" / "SEV_apcer_por_ataque.csv")

    # ---- figura: painel geral + um por ataque, mesmo eixo y (0-100) ----
    paineis = [("todos os ataques", "ALL")] + [(a, a) for a in ATTACKS]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), sharex=True, sharey=True,
                             constrained_layout=True)
    xs = [SEVERITY[n] for n in niveis]
    for ax, (titulo, chave) in zip(axes.flat, paineis):
        d = s[s["attack"] == chave].groupby(["method", "fator"])["apcer"].mean()
        ax.axvline(1.0, color=TEXTO2, lw=1, ls=":", zorder=0)
        for met in metodos:
            y = d.loc[met].reindex(xs)
            ax.plot(xs, y.values, color=CORES[met], lw=2, marker=MARCAS[met], ms=7,
                    mec="white", mew=1.5, label=NOMES[met], zorder=3)
        ax.set_title(titulo, fontsize=11, color=TEXTO,
                     fontweight="bold" if chave == "ALL" else "normal")
        ax.set_ylim(-3, 103)
        ax.set_xticks(xs, [f"{n}\nx{SEVERITY[n]:g}" for n in niveis], fontsize=9)
        ax.grid(axis="y", color=GRADE, lw=0.8)
        ax.tick_params(colors=TEXTO2, length=0)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        for sp in ["left", "bottom"]:
            ax.spines[sp].set_color(GRADE)
    axes[0, 0].annotate("intensidade\ndo treino", xy=(1.0, 97), xytext=(1.05, 97),
                        fontsize=8, color=TEXTO2, va="top")
    for ax in axes[:, 0]:
        ax.set_ylabel("APCER (%) - falsas aceitas", color=TEXTO)
    axes[1, 1].set_xlabel("severidade do ataque no teste (fator sobre a intensidade do treino)",
                          fontsize=10, color=TEXTO)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=len(metodos), frameon=False, fontsize=10)
    fig.suptitle("Severidade (E4): modelo do cenário A, limiar da validação (BPCER 5%); "
                 "média de 3 sementes", fontsize=11, color=TEXTO)
    fig.savefig(RESULTS / "figures" / "SEV_curvas.png", dpi=150)
    plt.close(fig)

    print("APCER geral (%) por nível de severidade, média ± desvio entre sementes:")
    print(geral.to_string())
    print("\nBPCER médio (%) (igual em todos os níveis: mesmas legítimas):")
    print(bp.round(1).reindex(metodos).to_string())
    print("\nAPCER (%) por ataque e nível:")
    print(por.reindex(metodos, level=0).to_string())


if __name__ == "__main__":
    main()
