"""Tabelas e figuras finais do relatório (todos os métodos: clássicos e CNNs).

Uso:
    python src/collect_results.py && python src/make_figures.py

Lê results/metrics.csv, results/timings.csv e results/scores/*.csv. Qualquer
método que aparecer nesses arquivos entra automaticamente (as CNNs do fluxo 2
entram sem mudar nada; para ter nome bonito e cor fixa, acrescente o método em
METODOS abaixo).

Saída em results/final/:
    tabelas.md                    todas as tabelas, com legenda, prontas para o relatório
    tabela1_cenarioA.csv          E1: APCER, BPCER, acurácia, F1, pior caso, tempo
    tabela2_A_por_ataque.csv      E1: APCER por ataque
    tabela3_cenarioB.csv          E2: resumo do leave-one-attack-out e degradação média
    tabela4_B_reservado.csv       E2: APCER no ataque reservado, por ataque
    tabela5_B_degradacao.csv      E2: degradação = APCER_B(X) - APCER_A(X)
    tabela6_E3_resumo.csv         E3: APCER na diagonal e fora dela (matriz 5x5)
    tabela7_E4_severidade.csv     E4: APCER geral por nível de severidade
    figura1_confusao_A.png        matrizes de confusão do cenário A (soma das sementes)
    figura2_A_vs_B.png            APCER de cada ataque visto (A) x reservado (B)
    figura3_E3_matrizes.png       matrizes de generalização 5x5
    figura4_E4_severidade.png     curvas APCER x severidade
    figura5_aceitos_B.png         ataques reservados aceitos como legítimos
    figura6_custo.png             tempo de treino x APCER no ataque reservado

Convenções: valores em %, média ± desvio padrão entre sementes (quando há mais
de uma). Nas tabelas .md os decimais usam vírgula; nos .csv, ponto.
"""
import re
import shutil
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prepare_data import ATTACKS, SEVERITY

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = RESULTS / "final"

# ordem de exibição, nome, família e cor FIXA de cada método (a cor segue o
# método: acrescentar uma CNN não muda a cor dos outros). Paleta categórica
# validada para daltonismo; marcadores diferentes como segunda codificação.
METODOS = {
    "baseline_pixel":     ("Baseline (pixel)",  "controle", "#ee7fac", "v"),
    "lbp_svm":            ("LBP + SVM",         "clássico", "#257de0", "o"),
    "lbp_rf":             ("LBP + RF",          "clássico", "#f47230", "s"),
    "hog_svm":            ("HOG + SVM",         "clássico", "#00b894", "^"),
    "gabor_svm":          ("Gabor + SVM",       "clássico", "#f2a600", "D"),
    "resnet18":           ("ResNet18",          "deep",     "#008a17", "P"),
    "efficientnet_b0":    ("EfficientNet-B0",   "deep",     "#6a4ce2", "X"),
    "mobilenet_v3_small": ("MobileNetV3-Small", "deep",     "#ec4647", "*"),
}
OUTRAS_MARCAS = ["h", "p", "<", ">", "8"]
TEXTO, TEXTO2, GRADE = "#1a1a1a", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRADE, "axes.labelcolor": TEXTO,
                     "xtick.color": TEXTO2, "ytick.color": TEXTO2})


# ----------------------------- utilidades -----------------------------
def ordem(metodos):
    conhecidos = [m for m in METODOS if m in metodos]
    return conhecidos + sorted(set(metodos) - set(METODOS))


def nome(m):
    return METODOS[m][0] if m in METODOS else m


def familia(m):
    return METODOS[m][1] if m in METODOS else "deep"


def estilo(m, todos):
    if m in METODOS:
        return METODOS[m][2], METODOS[m][3]
    extras = [x for x in todos if x not in METODOS]
    return "#8a8a8a", OUTRAS_MARCAS[extras.index(m) % len(OUTRAS_MARCAS)]


def pm(media, desvio, casas=1):
    """'12.3 ± 1.2' (ou só a média, se houver uma semente)."""
    if pd.isna(media):
        return "-"
    if pd.isna(desvio):
        return f"{media:.{casas}f}"
    return f"{media:.{casas}f} ± {desvio:.{casas}f}"


def agrega(df, por, col):
    """Média e desvio entre sementes -> texto 'm ± d'."""
    g = df.groupby(por)[col].agg(["mean", "std"])
    return g.apply(lambda r: pm(r["mean"], r["std"]), axis=1)


def limpa_eixos(ax, grade_y=True):
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
    if grade_y:
        ax.grid(axis="y", color=GRADE, lw=0.8)
        ax.set_axisbelow(True)


class Tabelas:
    """Guarda cada tabela em .csv e acumula tabelas.md (decimal com vírgula)."""

    def __init__(self):
        self.md = ["# Tabelas finais\n",
                   "Valores em %, média ± desvio padrão entre sementes. "
                   "Limiar fixado na validação para BPCER = 5%.\n"]

    def add(self, arquivo, titulo, df, nota=""):
        df.to_csv(OUT / arquivo)
        d = df.copy()
        d.index = [nome(i) if isinstance(i, str) else i for i in d.index]
        d = d.astype(str).replace({"<NA>": "-", "nan": "-"}).apply(lambda c: c.str.replace(".", ",", regex=False))
        # vírgula decimal só entre dígitos (não estraga "p.p.")
        cab = [d.index.name or "método"] + [re.sub(r"(\d)\.(\d)", r"\1,\2", str(c)) for c in d.columns]
        linhas = ["| " + " | ".join(cab) + " |", "|" + "---|" * len(cab)]
        linhas += ["| " + " | ".join([str(i)] + list(r)) + " |" for i, r in d.iterrows()]
        self.md += [f"\n## {titulo}\n", *linhas]
        if nota:
            self.md.append(f"\n{nota}")
        self.latex(Path(arquivo).stem, cab, d)

    @staticmethod
    def latex(stem, cab, d):
        """Só o tabular (booktabs) em artigo/tabelas/<stem>.tex; legenda fica no artigo."""
        def esc(x):
            x = str(x).replace("\\", "").replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
            return x.replace("±", r"$\pm$")
        cols = "l" + "c" * (len(cab) - 1)
        out = [f"% gerado por src/make_figures.py - não editar à mão",
               rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
               " & ".join(esc(c) for c in cab) + r" \\", r"\midrule"]
        out += [" & ".join([esc(i)] + [esc(v) for v in r]) + r" \\" for i, r in d.iterrows()]
        out += [r"\bottomrule", r"\end{tabular}"]
        dst = ROOT / "artigo" / "tabelas"
        dst.mkdir(parents=True, exist_ok=True)
        (dst / f"{stem}.tex").write_text("\n".join(out) + "\n", encoding="utf-8")

    def salva(self):
        (OUT / "tabelas.md").write_text("\n".join(self.md) + "\n", encoding="utf-8")


# ------------------------------- tabelas -------------------------------
def tabelas(m, t, T):
    a = m[m["scenario"] == "A"]
    metodos = ordem(m["method"].unique())

    # Tabela 1 (E1): métricas gerais do cenário A + tempo de treino
    geral = a[a["attack"] == "ALL"].copy()
    for c in ["apcer", "bpcer", "accuracy", "f1"]:
        geral[c] *= 100
    pior = a[a["attack"] == "WORST_CASE"].assign(apcer=lambda d: d["apcer"] * 100)
    tA = t[t["scenario"] == "A"].copy()
    tcols = [c for c in tA.columns if c.startswith("t_") and c.endswith("_s")]
    tA["t_total"] = tA[tcols].sum(axis=1, min_count=1)
    tab1 = pd.DataFrame({
        "família": {x: familia(x) for x in metodos},
        "sementes": geral.groupby("method")["seed"].nunique(),
        "APCER": agrega(geral, "method", "apcer"),
        "BPCER": agrega(geral, "method", "bpcer"),
        "acurácia": agrega(geral, "method", "accuracy"),
        "F1": agrega(geral, "method", "f1"),
        "pior caso (APCER)": agrega(pior, "method", "apcer"),
        "tempo de treino (s)": tA.groupby("method")["t_total"].mean().round(0).astype("Int64"),
    }).reindex(metodos)
    tab1.index.name = "método"
    T.add("tabela1_cenarioA.csv", "Tabela 1 - Cenário A (ataques conhecidos): desempenho geral", tab1,
          "Pior caso = maior APCER entre os 5 ataques (ISO/IEC 30107-3). Tempo de treino "
          "(média das sementes): clássicos = extração de features + busca de hiperparâmetros + "
          "treino final, no processador e com outras rodadas em paralelo; CNNs = leitura das "
          "imagens + ajuste fino com escolha da época, na placa de vídeo, uma rodada por vez. "
          "Os ambientes diferem: os tempos são só indicativos.")

    # Tabela 2 (E1): APCER por ataque no A
    pa = a[a["attack"].isin(ATTACKS)].assign(apcer=lambda d: d["apcer"] * 100)
    tab2 = agrega(pa, ["method", "attack"], "apcer").unstack().reindex(index=metodos, columns=ATTACKS)
    tab2.index.name = "método"
    T.add("tabela2_A_por_ataque.csv", "Tabela 2 - Cenário A: APCER por tipo de ataque", tab2)

    # E2: APCER no ataque reservado e degradação, por semente
    b = m[m["scenario"] == "B"]
    if b.empty:
        return
    bh = b[b["attack"] == b["held_out"]][["method", "attack", "seed", "apcer"]]
    d = bh.merge(pa[["method", "attack", "seed", "apcer"]], on=["method", "attack", "seed"],
                 suffixes=("_B", "_A"), how="left")
    d["apcer_B"] *= 100
    d["degr"] = d["apcer_B"] - d["apcer_A"]
    ps = d.groupby(["method", "seed"])[["apcer_B", "degr"]].mean().reset_index()
    gb = b[b["attack"] == "ALL"].assign(apcer=lambda x: x["apcer"] * 100, bpcer=lambda x: x["bpcer"] * 100)
    pb = b[b["attack"] == "WORST_CASE"].assign(apcer=lambda x: x["apcer"] * 100)
    mb = ordem(b["method"].unique())
    tab3 = pd.DataFrame({
        "APCER (teste todo)": agrega(gb, "method", "apcer"),
        "BPCER": agrega(gb, "method", "bpcer"),
        "pior caso": agrega(pb, "method", "apcer"),
        "APCER no reservado (média dos 5)": agrega(ps, "method", "apcer_B"),
        "degradação média (p.p.)": agrega(ps, "method", "degr"),
    }).reindex(mb)
    tab3.index.name = "método"
    T.add("tabela3_cenarioB.csv", "Tabela 3 - Cenário B (leave-one-attack-out): resumo", tab3,
          "Cada linha resume 5 rodadas (uma por ataque reservado) x sementes. "
          "Degradação = APCER no ataque quando reservado (B) - APCER no mesmo ataque quando visto (A), "
          "em pontos percentuais.")

    tab4 = agrega(d, ["method", "attack"], "apcer_B").unstack().reindex(index=mb, columns=ATTACKS)
    tab4.index.name = "método"
    T.add("tabela4_B_reservado.csv",
          "Tabela 4 - Cenário B: APCER no ataque reservado (não visto no treino)", tab4,
          "Coluna = ataque que ficou fora do treino e da validação.")
    tab5 = agrega(d, ["method", "attack"], "degr").unstack().reindex(index=mb, columns=ATTACKS)
    tab5.index.name = "método"
    T.add("tabela5_B_degradacao.csv",
          "Tabela 5 - Degradação por ataque: APCER_B - APCER_A (p.p.)", tab5)
    return d


def tabela_E3(m, T):
    s = m[(m["scenario"] == "S") & m["attack"].isin(ATTACKS)].assign(apcer=lambda d: d["apcer"] * 100)
    if s.empty:
        return None
    diag = s["attack"] == s["held_out"]
    ps = (s.assign(diag=diag).groupby(["method", "seed", "diag"])["apcer"].mean()
           .unstack().rename(columns={True: "diag", False: "fora"}).reset_index())
    ms = ordem(s["method"].unique())
    tab6 = pd.DataFrame({
        "sementes": s.groupby("method")["seed"].nunique(),
        "diagonal (ataque visto)": agrega(ps, "method", "diag"),
        "fora da diagonal (outros ataques)": agrega(ps, "method", "fora"),
    }).reindex(ms)
    tab6.index.name = "método"
    T.add("tabela6_E3_resumo.csv",
          "Tabela 6 - E3, matriz de generalização: treina com UM ataque, testa em todos", tab6,
          "Fora da diagonal = média dos 20 pares (ataque de treino != ataque de teste).")
    return s


def tabela_E4(m, T):
    v = m[(m["scenario"] == "SEV") & (m["attack"] == "ALL")].assign(apcer=lambda d: d["apcer"] * 100)
    if v.empty:
        return
    niveis = [n for n in SEVERITY if n in v["held_out"].unique()]
    tab7 = agrega(v, ["method", "held_out"], "apcer").unstack().reindex(
        index=ordem(v["method"].unique()), columns=niveis)
    tab7.columns = [f"{n} (x{SEVERITY[n]:g})" for n in niveis]
    tab7.index.name = "método"
    T.add("tabela7_E4_severidade.csv",
          "Tabela 7 - E4, severidade: APCER (todos os ataques) por intensidade do ataque no teste",
          tab7, "Modelo e limiar do cenário A; x1 = intensidade usada no treino.")


# ------------------------------- figuras -------------------------------
def fig_confusao(m):
    a = m[(m["scenario"] == "A") & (m["attack"] == "ALL")]
    metodos = ordem(a["method"].unique())
    soma = a.groupby("method")[["tn", "fp", "fn", "tp"]].sum()
    n = len(metodos)
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 3.1 * rows + 0.6),
                             constrained_layout=True, squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax, met in zip(axes.flat, metodos):
        tn, fp, fn, tp = soma.loc[met]
        mat = np.array([[tn, fp], [fn, tp]], float)
        pct = mat / mat.sum(axis=1, keepdims=True) * 100  # % por classe verdadeira
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{int(mat[i, j])}\n({pct[i, j]:.1f}%)", ha="center", va="center",
                        fontsize=9, color="white" if pct[i, j] > 55 else TEXTO)
        ax.set_xticks([0, 1], ["legítima", "ataque"])
        ax.set_yticks([0, 1], ["legítima", "ataque"])
        ax.set_xlabel("previsto", fontsize=9)
        ax.set_ylabel("verdadeiro", fontsize=9)
        ax.set_title(nome(met), fontsize=10, color=TEXTO)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle("Figura 1 - Matrizes de confusão, cenário A (soma das sementes; % por linha)",
                 fontsize=11)
    fig.savefig(OUT / "figura1_confusao_A.png", dpi=150)
    plt.close(fig)


def fig_A_vs_B(d):
    """Halteres: APCER de cada ataque quando visto (A, vazio) e reservado (B, cheio)."""
    g = d.groupby(["method", "attack"])[["apcer_A", "apcer_B"]].mean()
    metodos = ordem(d["method"].unique())
    fig, axes = plt.subplots(1, len(ATTACKS), figsize=(13, 0.45 * len(metodos) + 2.2),
                             sharey=True, sharex=True, constrained_layout=True)
    y = np.arange(len(metodos))[::-1]
    for ax, atk in zip(axes, ATTACKS):
        for yi, met in zip(y, metodos):
            cor, mk = estilo(met, metodos)
            va, vb = g.loc[(met, atk)]
            ax.plot([va, vb], [yi, yi], color=cor, lw=2, alpha=0.6, solid_capstyle="round")
            ax.plot(va, yi, marker=mk, ms=8, mfc="white", mec=cor, mew=2, ls="none")
            ax.plot(vb, yi, marker=mk, ms=8, color=cor, mec="white", mew=1, ls="none")
        ax.set_title(f"reservado: {atk}", fontsize=10, color=TEXTO)
        ax.set_xlim(-4, 104)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(axis="x", color=GRADE, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ["top", "right", "left"]:
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_yticks(y, [nome(x) for x in metodos])
    axes[len(ATTACKS) // 2].set_xlabel("APCER (%) no ataque - falsas aceitas")
    h = [plt.Line2D([], [], marker="o", mfc="white", mec=TEXTO2, mew=2, ls="none", ms=8),
         plt.Line2D([], [], marker="o", color=TEXTO2, ls="none", ms=8)]
    fig.legend(h, ["visto no treino (cenário A)", "não visto (cenário B)"],
               loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle("Figura 2 - Quanto cada método piora quando o ataque não foi visto no treino "
                 "(média das sementes)", fontsize=11)
    fig.savefig(OUT / "figura2_A_vs_B.png", dpi=150)
    plt.close(fig)


def fig_E3(s):
    metodos = ordem(s["method"].unique())
    n = len(metodos)
    cols = min(n, 3 if n <= 6 else 4)
    rows = int(np.ceil(n / cols))
    W, H = 3.5 * cols + 1.4, 3.9 * rows + 0.9
    fig, axes = plt.subplots(rows, cols, figsize=(W, H), squeeze=False)
    fig.subplots_adjust(left=0.9 / W, right=1 - 1.3 / W, top=1 - 0.95 / H, bottom=0.5 / H,
                        hspace=0.42, wspace=0.12)
    for ax in axes.flat[n:]:
        ax.axis("off")
    off = ~np.eye(len(ATTACKS), dtype=bool)
    for k, (ax, met) in enumerate(zip(axes.flat, metodos)):
        v = (s[s["method"] == met].pivot_table(index="held_out", columns="attack", values="apcer",
                                               aggfunc="mean")
             .reindex(index=ATTACKS, columns=ATTACKS).values)
        im = ax.imshow(v, cmap="Blues", vmin=0, vmax=100)
        for i in range(len(ATTACKS)):
            for j in range(len(ATTACKS)):
                ax.text(j, i, f"{v[i, j]:.0f}", ha="center", va="center", fontsize=8.5,
                        color="white" if v[i, j] > 55 else TEXTO,
                        fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(len(ATTACKS)), ATTACKS, fontsize=8.5)
        ax.set_xlabel("ataque no teste", fontsize=9, color=TEXTO2)
        ax.set_yticks(range(len(ATTACKS)), ATTACKS if k % cols == 0 else [""] * len(ATTACKS),
                      fontsize=8.5)
        ax.tick_params(length=0)
        ax.set_title(f"{nome(met)}\nfora da diagonal: {np.nanmean(v[off]):.0f}%", fontsize=10)
        for sp in ax.spines.values():
            sp.set_visible(False)
        if k % cols == 0:
            ax.set_ylabel("ataque no treino")
    cb = fig.colorbar(im, cax=fig.add_axes([1 - 1.0 / W, 0.3, 0.18 / W, 0.4]))
    cb.set_label("APCER (%) - falsas aceitas")
    cb.outline.set_visible(False)
    fig.suptitle("Figura 3 - Matriz de generalização: treina com um ataque, testa em cada um\n"
                 "(média das sementes; diagonal em negrito)", fontsize=11, y=1 - 0.12 / H)
    fig.savefig(OUT / "figura3_E3_matrizes.png", dpi=150)
    plt.close(fig)


def fig_E4(m):
    v = m[m["scenario"] == "SEV"].assign(apcer=lambda d: d["apcer"] * 100)
    if v.empty:
        return
    v["fator"] = v["held_out"].map(SEVERITY)
    metodos = ordem(v["method"].unique())
    xs = sorted(v["fator"].unique())
    paineis = [("todos os ataques", "ALL")] + [(x, x) for x in ATTACKS]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.4), sharex=True, sharey=True,
                             constrained_layout=True)
    inv = {f: n for n, f in SEVERITY.items()}
    for ax, (titulo, chave) in zip(axes.flat, paineis):
        g = v[v["attack"] == chave].groupby(["method", "fator"])["apcer"].mean()
        ax.axvline(1.0, color=TEXTO2, lw=1, ls=":", zorder=0)
        for met in metodos:
            cor, mk = estilo(met, metodos)
            yv = g.loc[met].reindex(xs).values
            ax.plot(xs, yv, color=cor, lw=2, marker=mk, ms=7, mec="white", mew=1.2,
                    label=nome(met), zorder=3)
        ax.set_title(titulo, fontsize=11, fontweight="bold" if chave == "ALL" else "normal")
        ax.set_ylim(-3, 103)
        ax.set_xticks(xs, [f"{inv[x]}\nx{x:g}" for x in xs], fontsize=9)
        limpa_eixos(ax)
    axes[0, 0].annotate("intensidade\ndo treino", xy=(1.0, 97), xytext=(1.05, 97),
                        fontsize=8, color=TEXTO2, va="top")
    for ax in axes[:, 0]:
        ax.set_ylabel("APCER (%) - falsas aceitas")
    axes[1, 1].set_xlabel("severidade do ataque no teste (fator sobre a intensidade do treino)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=min(len(metodos), 5), frameon=False)
    fig.suptitle("Figura 4 - Severidade: modelo do cenário A, limiar da validação (BPCER 5%); "
                 "média das sementes", fontsize=11)
    fig.savefig(OUT / "figura4_E4_severidade.png", dpi=150)
    plt.close(fig)


def fig_aceitos(m, n_cols=6, seed=0):
    """Ataques RESERVADOS (cenário B) que o método aceitou como legítimos."""
    b = m[(m["scenario"] == "B") & (m["attack"] == "ALL") & (m["seed"] == seed)]
    dados = ROOT / "data" / f"processed_s{seed}"
    if b.empty or not dados.exists():
        print(f"[figura 5] pulada (sem cenário B ou sem {dados.name})")
        return
    metodos = ordem(b["method"].unique())
    fig, axes = plt.subplots(len(metodos), n_cols, figsize=(1.75 * n_cols + 1.4, 1.95 * len(metodos)),
                             squeeze=False)
    for r, met in enumerate(metodos):
        aceitos = []
        for _, run in b[b["method"] == met].iterrows():
            f = RESULTS / "scores" / f"{met}_B_{run['held_out']}_{seed}.csv"
            if not f.exists():
                continue
            sc = pd.read_csv(f)
            sc = sc[(sc["split"] == "test") & (sc["attack"] == run["held_out"])]
            ac = sc[sc["score"] <= run["threshold"]].copy()  # previsto legítimo
            ac["margem"] = run["threshold"] - ac["score"]
            aceitos.append(ac.sort_values("margem", ascending=False))
        # alterna entre os tipos de ataque, do aceito "com mais certeza" para o menos
        escolhidos = []
        filas = [x.to_dict("records") for x in aceitos if len(x)]
        while len(escolhidos) < n_cols and any(filas):
            for fila in filas:
                if fila and len(escolhidos) < n_cols:
                    escolhidos.append(fila.pop(0))
        total = sum(len(x) for x in aceitos)
        for c in range(n_cols):
            ax = axes[r, c]
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(GRADE)
            if c < len(escolhidos):
                img = cv2.imread(str(dados / escolhidos[c]["path"]), cv2.IMREAD_GRAYSCALE)
                ax.imshow(img, cmap="gray", vmin=0, vmax=255)
                ax.set_title(escolhidos[c]["attack"], fontsize=9, color=TEXTO2)
            elif c == 0:
                ax.text(0.5, 0.5, "nenhum\naceito", ha="center", va="center", color=TEXTO2,
                        transform=ax.transAxes)
            if c == 0:
                ax.set_ylabel(f"{nome(met)}\n({total} aceitos)", fontsize=9.5, color=TEXTO)
    fig.suptitle(f"Figura 5 - Ataques NÃO vistos no treino (cenário B) aceitos como legítimos "
                 f"(semente {seed}; título = tipo de ataque reservado)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "figura5_aceitos_B.png", dpi=150)
    plt.close(fig)


def fig_custo(m, t, d):
    if d is None or t.empty:
        return
    tA = t[t["scenario"] == "A"].copy()
    tcols = [c for c in tA.columns if c.startswith("t_") and c.endswith("_s")]
    tA["t_total"] = tA[tcols].sum(axis=1, min_count=1)
    custo = tA.groupby("method")["t_total"].mean()
    desemp = d.groupby("method")["apcer_B"].mean()
    metodos = [x for x in ordem(custo.index) if x in desemp.index]
    fig, ax = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)
    for met in metodos:
        cor, mk = estilo(met, metodos)
        ax.plot(custo[met], desemp[met], marker=mk, ms=11, color=cor, mec="white", mew=1.5, ls="none")
    ax.set_xscale("log")
    ticks = [t for t in [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
             if custo.min() / 2 <= t <= custo.max() * 2]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.margins(x=0.18)
    ax.set_xlabel("tempo de treino no cenário A (s, escala log): features + busca + treino final\n"
                  "(clássicos no processador, em paralelo; CNNs na placa de vídeo: valores indicativos)")
    ax.set_ylabel("APCER (%) no ataque reservado (B)")
    ax.set_ylim(bottom=0)
    limpa_eixos(ax)
    ax.grid(axis="x", color=GRADE, lw=0.8)
    ax.set_title("Figura 6 - Custo x generalização\n"
                 "mais embaixo = generaliza melhor; mais à esquerda = mais barato", fontsize=10.5)
    # rótulos diretos: cada um tenta posições ao redor do ponto até não colidir
    fig.canvas.draw()
    from matplotlib.transforms import Bbox
    r = 8 * fig.dpi / 72  # meia largura de um marcador, em pixels
    ocupados = [Bbox.from_extents(x - r, y - r, x + r, y + r) for x, y in
                (ax.transData.transform((custo[mt], desemp[mt])) for mt in metodos)]
    tentativas = [(9, 0, "left"), (9, 11, "left"), (9, -11, "left"), (-9, 0, "right"),
                  (-9, 11, "right"), (-9, -11, "right"), (9, 22, "left"), (9, -22, "left")]
    for met in sorted(metodos, key=lambda x: desemp[x]):
        for dx, dy, ha in tentativas:
            txt = ax.annotate(nome(met), (custo[met], desemp[met]), xytext=(dx, dy),
                              textcoords="offset points", va="center", ha=ha, fontsize=9, color=TEXTO)
            bb = txt.get_window_extent(fig.canvas.get_renderer()).expanded(1.05, 1.15)
            proprio = ocupados[metodos.index(met)]  # o rótulo encosta no próprio ponto
            if not any(bb.overlaps(o) for o in ocupados if o is not proprio):
                ocupados.append(bb)
                break
            txt.remove()
        else:
            ax.annotate(nome(met), (custo[met], desemp[met]), xytext=(9, 0),
                        textcoords="offset points", va="center", fontsize=9, color=TEXTO)
    fig.savefig(OUT / "figura6_custo.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(RESULTS / "metrics.csv")
    t = pd.read_csv(RESULTS / "timings.csv") if (RESULTS / "timings.csv").exists() else pd.DataFrame()
    T = Tabelas()
    d = tabelas(m, t, T)
    s = tabela_E3(m, T)
    tabela_E4(m, T)
    T.salva()

    fig_confusao(m)
    if d is not None:
        fig_A_vs_B(d)
    if s is not None:
        fig_E3(s)
    fig_E4(m)
    fig_aceitos(m)
    fig_custo(m, t, d)
    # cópia das figuras para o artigo (LaTeX/Overleaf usa artigo/figuras/)
    fig_artigo = ROOT / "artigo" / "figuras"
    fig_artigo.mkdir(parents=True, exist_ok=True)
    for f in list(OUT.glob("*.png")) + [RESULTS / "figures" / "ataques_mesmo_dedo.png"]:
        if f.exists():
            shutil.copy2(f, fig_artigo / f.name)
    print(f"métodos: {', '.join(nome(x) for x in ordem(m['method'].unique()))}")
    print(f"tabelas e figuras em {OUT}:")
    for f in sorted(OUT.iterdir()):
        print("  ", f.name)


if __name__ == "__main__":
    main()
