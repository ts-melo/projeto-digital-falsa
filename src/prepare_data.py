"""Gera o dataset PAD sintético a partir do SOCOFing (pasta Real/).

Uso:
    python src/prepare_data.py --socofing data/raw/SOCOFing/Real --out data/processed --seed 0

Saída:
    data/processed/images/*.png
    data/processed/metadata.csv  (path, label, attack, subject, split)
        label: 0 = legítimo, 1 = ataque
        attack: 'live' ou nome da transformação

AVISO PARA O RELATÓRIO: os ataques são TRANSFORMAÇÕES DE IMAGEM, não
ataques físicos. O cenário B mede generalização entre transformações.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

IMG_SIZE = 128
ATTACKS = ["blur", "noise", "dilate", "print", "elastic"]


# ---------- transformações (entrada/saída: uint8, tons de cinza) ----------
def atk_blur(img, rng):
    k = int(rng.choice([5, 7, 9]))
    out = cv2.GaussianBlur(img, (k, k), 0)
    return cv2.convertScaleAbs(out, alpha=rng.uniform(0.7, 0.9), beta=rng.uniform(10, 30))


def atk_noise(img, rng):
    noise = rng.normal(0, rng.uniform(15, 30), img.shape)
    out = img.astype(np.float32) * rng.uniform(0.6, 0.8) + 40 + noise
    return np.clip(out, 0, 255).astype(np.uint8)


def atk_dilate(img, rng):
    # cristas escuras sobre fundo claro: erode() engrossa as cristas
    kernel = np.ones((3, 3), np.uint8)
    return cv2.erode(img, kernel, iterations=int(rng.integers(1, 3)))


def atk_print(img, rng):
    bs = int(rng.choice([11, 15, 21]))
    out = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY, bs, 5)
    out = cv2.GaussianBlur(out, (3, 3), 0)
    speckle = rng.random(out.shape) < 0.02
    out[speckle] = 255 - out[speckle]
    return out


def atk_elastic(img, rng):
    h, w = img.shape
    alpha, sigma = rng.uniform(4, 8), rng.uniform(4, 6)
    dx = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), sigma) * alpha * 10
    dy = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), sigma) * alpha * 10
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    return cv2.remap(img, (xs + dx).astype(np.float32), (ys + dy).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


ATTACK_FN = {"blur": atk_blur, "noise": atk_noise, "dilate": atk_dilate,
             "print": atk_print, "elastic": atk_elastic}


# Moldura do SOCOFing (igual nas imagens 103x96 e 298x241): 2 px cinza em cima e
# à esquerda, 4 px pretos à direita e embaixo. Ela é cortada ANTES dos ataques:
# senão cada transformação altera a moldura de um jeito próprio e um classificador
# acerta olhando só a borda (verificado: AUC 0,9999 usando só 4 px de borda).
FRAME_CROP = dict(top=3, bottom=5, left=3, right=5)  # moldura + 1 px de folga


def read_raw(path):
    """Lê a imagem original em tons de cinza e remove a moldura."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    c = FRAME_CROP
    return img[c["top"]:img.shape[0] - c["bottom"], c["left"]:img.shape[1] - c["right"]]


def common_pipeline(img):
    """Aplicado a TODAS as imagens (legítimas e ataques)."""
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def subject_of(path: Path) -> str:
    return path.name.split("__")[0]  # '001__M_Left_index_finger.BMP' -> '001'


def main(socofing_real, out_dir, seed):
    rng = np.random.default_rng(seed)
    root, out = Path(socofing_real), Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in root.iterdir() if p.suffix.lower() == ".bmp")
    df = pd.DataFrame({"src": files, "subject": [subject_of(p) for p in files]})

    # divisão por sujeito: 70/15/15
    subjects = rng.permutation(df["subject"].unique())
    n = len(subjects)
    split_of = {}
    for i, s in enumerate(subjects):
        split_of[s] = "train" if i < 0.70 * n else ("val" if i < 0.85 * n else "test")
    df["split"] = df["subject"].map(split_of)

    # papel de cada imagem: metade legítima, metade vira ataque (dentro de cada split)
    df["role"] = "live"
    df["attack"] = "live"
    for sp in ["train", "val", "test"]:
        idx = rng.permutation(df.index[df["split"] == sp])
        spoof_idx = idx[: len(idx) // 2]
        df.loc[spoof_idx, "role"] = "spoof"
        # distribui os tipos de ataque de forma balanceada
        df.loc[spoof_idx, "attack"] = [ATTACKS[i % len(ATTACKS)] for i in range(len(spoof_idx))]

    rows = []
    for i, r in enumerate(df.itertuples()):
        img = read_raw(r.src)
        if img is None:
            continue
        if r.role == "spoof":
            img = ATTACK_FN[r.attack](img, rng)
        img = common_pipeline(img)
        rel = f"images/{i:06d}.png"
        cv2.imwrite(str(out / rel), img)
        rows.append({"path": rel, "label": int(r.role == "spoof"), "attack": r.attack,
                     "subject": r.subject, "split": r.split})

    meta = pd.DataFrame(rows)
    meta.to_csv(out / "metadata.csv", index=False)
    print(meta.groupby(["split", "attack"]).size().unstack(fill_value=0))
    # checagem de vazamento
    sub_splits = meta.groupby("subject")["split"].nunique()
    assert (sub_splits == 1).all(), "sujeito aparece em mais de um conjunto!"


# ---------- helpers para os cenários (usados pelos scripts de treino) ----------
def load_meta(processed_dir):
    return pd.read_csv(Path(processed_dir) / "metadata.csv")


def get_split(meta, split, scenario="A", held_out=None):
    """Cenário A: tudo.
    Cenário B: remove o ataque `held_out` de train e val; ele só aparece no teste.
    Cenário S (matriz de generalização, E3): train e val ficam só com legítimas
    + o ataque `held_out` (aqui, o ÚNICO ataque de treino); o teste tem todos."""
    m = meta[meta["split"] == split]
    if scenario == "B" and split in ("train", "val"):
        m = m[m["attack"] != held_out]
    if scenario == "S" and split in ("train", "val"):
        m = m[m["attack"].isin(["live", held_out])]
    return m.reset_index(drop=True)


def load_image(processed_dir, rel_path):
    img = cv2.imread(str(Path(processed_dir) / rel_path), cv2.IMREAD_GRAYSCALE)
    return img.astype(np.float32) / 255.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--socofing", required=True, help="pasta SOCOFing/Real")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.socofing, a.out, a.seed)
