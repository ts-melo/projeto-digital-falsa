"""Figuras de inspeção visual dos ataques sintéticos.

Uso:
    python src/show_examples.py --seed 0

Gera em results/figures/:
    ataques_mesmo_dedo.png    uma digital original e as 5 transformações aplicadas
                              a ELA (mesma função e mesmo pipeline de prepare_data.py)
    ataques_amostras.png      amostras reais do dataset processado, por classe
    ataques_severidade.png    mesma digital com cada ataque em cada nível de
                              severidade do E4 (sutil, leve, médio = treino, forte)
    ataques_intensidade.png   distribuição do brilho médio e do contraste por classe
                              (ajuda a entender por que o baseline trivial acerta)
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prepare_data import ATTACK_FN, ATTACKS, SEVERITY, common_pipeline, read_raw

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "results" / "figures"
CLASSES = ["live"] + ATTACKS
NOMES = {"live": "legítima", "blur": "blur", "noise": "noise", "dilate": "dilate",
         "print": "print", "elastic": "elastic"}


def fig_mesmo_dedo(raw_dir, rng, n_dedos=3):
    files = sorted(Path(raw_dir).glob("*.BMP"))
    escolhidos = [files[i] for i in rng.choice(len(files), n_dedos, replace=False)]
    fig, axes = plt.subplots(n_dedos, len(CLASSES), figsize=(2 * len(CLASSES), 2.2 * n_dedos))
    for r, f in enumerate(escolhidos):
        img = read_raw(f)
        for c, cls in enumerate(CLASSES):
            out = img if cls == "live" else ATTACK_FN[cls](img, rng)
            ax = axes[r, c]
            ax.imshow(common_pipeline(out), cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title("original" if cls == "live" else cls)
    fig.suptitle("Mesma digital, original e com cada transformação sintética")
    fig.tight_layout()
    fig.savefig(FIG / "ataques_mesmo_dedo.png", dpi=150)
    plt.close(fig)


def fig_severidade(raw_dir, seed):
    files = sorted(Path(raw_dir).glob("*.BMP"))
    f = files[np.random.default_rng(seed + 7).integers(len(files))]
    img = read_raw(f)
    niveis = list(SEVERITY)
    fig, axes = plt.subplots(len(ATTACKS), len(niveis) + 1,
                             figsize=(1.9 * (len(niveis) + 1), 2.0 * len(ATTACKS)))
    for r, atk in enumerate(ATTACKS):
        axes[r, 0].imshow(common_pipeline(img), cmap="gray", vmin=0, vmax=255)
        axes[r, 0].set_ylabel(atk, fontsize=11)
        for c, nv in enumerate(niveis, start=1):
            rng = np.random.default_rng(seed)  # mesmos sorteios em todos os níveis
            out = ATTACK_FN[atk](img, rng, SEVERITY[nv])
            axes[r, c].imshow(common_pipeline(out), cmap="gray", vmin=0, vmax=255)
        for c in range(len(niveis) + 1):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title("original" if c == 0 else
                                     f"{niveis[c - 1]} (x{SEVERITY[niveis[c - 1]]:g})", fontsize=10)
    fig.suptitle("Severidade (E4): mesma digital, mesmo sorteio, só a intensidade muda\n"
                 "médio = intensidade usada no treino", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "ataques_severidade.png", dpi=150)
    plt.close(fig)


def fig_amostras(data_dir, meta, rng, n=6):
    fig, axes = plt.subplots(len(CLASSES), n, figsize=(1.8 * n, 1.9 * len(CLASSES)))
    for r, cls in enumerate(CLASSES):
        paths = meta.loc[meta["attack"] == cls, "path"].values
        for c, p in enumerate(rng.choice(paths, n, replace=False)):
            img = cv2.imread(str(Path(data_dir) / p), cv2.IMREAD_GRAYSCALE)
            ax = axes[r, c]
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(NOMES[cls], fontsize=11)
    fig.suptitle("Amostras do dataset processado (128x128), por classe")
    fig.tight_layout()
    fig.savefig(FIG / "ataques_amostras.png", dpi=150)
    plt.close(fig)


def fig_intensidade(data_dir, meta):
    stats = []
    for p, cls in zip(meta["path"], meta["attack"]):
        img = cv2.imread(str(Path(data_dir) / p), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        stats.append((cls, img.mean(), img.std()))
    df = pd.DataFrame(stats, columns=["classe", "media", "desvio"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, col, titulo in [(axes[0], "media", "Brilho médio da imagem"),
                            (axes[1], "desvio", "Contraste (desvio padrão dos pixels)")]:
        dados = [df.loc[df["classe"] == c, col].values for c in CLASSES]
        ax.boxplot(dados, showfliers=False)
        ax.set_xticks(range(1, len(CLASSES) + 1), [NOMES[c] for c in CLASSES])
        ax.set_title(titulo)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "ataques_intensidade.png", dpi=150)
    plt.close(fig)
    return df.groupby("classe")[["media", "desvio"]].agg(["mean", "std"]).round(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw" / "SOCOFing" / "Real"))
    a = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    data_dir = ROOT / "data" / f"processed_s{a.seed}"
    meta = pd.read_csv(data_dir / "metadata.csv")
    rng = np.random.default_rng(a.seed)
    fig_mesmo_dedo(a.raw, rng)
    fig_severidade(a.raw, a.seed)
    fig_amostras(data_dir, meta, rng)
    print(fig_intensidade(data_dir, meta).reindex(CLASSES).to_string())
    print(f"figuras salvas em {FIG}")
