"""Matriz de generalização 5x5 (E3): treina com UM ataque, testa em cada ataque.

Uso:
    python src/collect_results.py && python src/summarize_S.py

Linha = ataque usado no treino; coluna = ataque do teste; valor = APCER (%)
médio nas sementes. Diagonal = ataque visto; fora da diagonal = transferência.

Salva:
    results/tables/S_matriz_<metodo>.csv     matriz 5x5 (média das sementes)
    results/tables/S_resumo_metodos.csv      APCER médio fora da diagonal por método
    results/figures/S_matriz_generalizacao.png   um heatmap por método, mesma escala
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ATTACKS = ["blur", "noise", "dilate", "print", "elastic"]
ORDEM = ["lbp_svm", "lbp_rf", "hog_svm", "gabor_svm", "baseline_pixel"]
NOMES = {"lbp_svm": "LBP + SVM", "lbp_rf": "LBP + RF", "hog_svm": "HOG + SVM",
         "gabor_svm": "Gabor + SVM", "baseline_pixel": "Baseline (pixel)"}


def main():
    m = pd.read_csv(RESULTS / "metrics.csv")
    s = m[(m["scenario"] == "S") & m["attack"].isin(ATTACKS)].copy()
    s["apcer"] *= 100
    metodos = [x for x in ORDEM if x in s["method"].unique()]
    (RESULTS / "tables").mkdir(parents=True, exist_ok=True)
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)

    mats, resumo = {}, []
    for met in metodos:
        d = s[s["method"] == met]
        mat = d.pivot_table(index="held_out", columns="attack", values="apcer",
                            aggfunc="mean").reindex(index=ATTACKS, columns=ATTACKS)
        mats[met] = mat
        mat.round(1).to_csv(RESULTS / "tables" / f"S_matriz_{met}.csv")
        off = ~np.eye(len(ATTACKS), dtype=bool)
        # fora da diagonal, por semente -> média e desvio entre sementes
        por_semente = []
        for seed, ds in d.groupby("seed"):
            ms = ds.pivot_table(index="held_out", columns="attack", values="apcer") \
                   .reindex(index=ATTACKS, columns=ATTACKS).values
            por_semente.append(np.nanmean(ms[off]))
        resumo.append(dict(method=met, sementes=d["seed"].nunique(),
                           diagonal=np.nanmean(np.diag(mat.values)),
                           fora_diagonal=np.mean(por_semente),
                           fora_diagonal_std=np.std(por_semente, ddof=1) if len(por_semente) > 1 else np.nan))
    res = pd.DataFrame(resumo).set_index("method").round(2)
    res.to_csv(RESULTS / "tables" / "S_resumo_metodos.csv")

    # heatmaps: mesma escala 0-100 para comparar métodos; sequencial de um só tom
    n = len(metodos)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n + 1, 4.6), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, met in zip(axes, metodos):
        v = mats[met].values
        im = ax.imshow(v, cmap="Blues", vmin=0, vmax=100)
        for i in range(len(ATTACKS)):
            for j in range(len(ATTACKS)):
                cor = "white" if v[i, j] > 55 else "#1a1a1a"
                peso = "bold" if i == j else "normal"
                ax.text(j, i, f"{v[i, j]:.0f}", ha="center", va="center",
                        fontsize=9, color=cor, fontweight=peso)
        ax.set_xticks(range(len(ATTACKS)), ATTACKS, rotation=45, ha="right", fontsize=9)
        ax.set_yticks(range(len(ATTACKS)), ATTACKS if ax is axes[0] else [""] * len(ATTACKS), fontsize=9)
        ax.tick_params(length=0)
        ax.set_title(f"{NOMES[met]}\nfora da diag.: {res.loc[met, 'fora_diagonal']:.0f}%", fontsize=10)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel("ataque no treino")
    fig.supxlabel("ataque no teste", fontsize=10)
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label("APCER (%) - falsas aceitas")
    cb.outline.set_visible(False)
    fig.suptitle("Matriz de generalização: treina com um ataque, testa em cada um "
                 "(média das sementes; diagonal em negrito)", fontsize=11, y=0.99)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.92))  # espaço para o título geral
    fig.savefig(RESULTS / "figures" / "S_matriz_generalizacao.png", dpi=150)
    plt.close(fig)

    for met in metodos:
        print(f"\n{NOMES[met]} (linha = treino, coluna = teste), APCER %:")
        print(mats[met].round(0).to_string())
    print("\nResumo:")
    print(res.to_string())


if __name__ == "__main__":
    main()
