"""Deep learning (CNNs pré-treinadas no ImageNet, ajuste fino) para PAD.

Uso:
    python src/train_cnn.py --method resnet18 --scenario A --seed 0
    python src/train_cnn.py --method resnet18 --scenario B --held_out blur --seed 0
    python src/train_cnn.py --method resnet18 --scenario S --held_out blur --seed 0
    python src/train_cnn.py --method resnet18 --scenario A --seed 0 --severity

Métodos: resnet18, efficientnet_b0, mobilenet_v3_small (ver MODELS).

Mesmos cenários, dados, saídas e avaliação de train_classic.py (ver lá):
    results/scores/<tag>.csv, results/metrics/<tag>.csv, results/timings/<tag>.csv
    com tag = <method>_<scenario>_<held_out>_<seed>. Pesos do melhor modelo em
    results/models/<tag>.pt (fora do git; servem para o Grad-CAM).

Protocolo:
    - rede com pesos do ImageNet; a primeira convolução recebe 1 canal (tons de
      cinza): seus pesos RGB são SOMADOS (w.sum(1)), o que equivale a dar a
      mesma imagem cinza nos 3 canais;
    - entrada 128x128 (tamanho do dataset), normalizada com a média/desvio do
      ImageNet em tons de cinza; aumento de dados só com espelhamento horizontal
      (não usar blur, ruído etc., que imitariam os próprios ataques);
    - perda de entropia cruzada com pesos balanceados por classe (como o
      class_weight="balanced" dos clássicos), AdamW + cosseno;
    - parada antecipada: avalia a AUC na validação a cada época e fica com a
      MELHOR época (mesmo critério da busca de hiperparâmetros dos clássicos);
    - score = logit(ataque) - logit(legítimo) (alto = ataque);
    - sementes fixas (random, numpy, torch) e cuDNN determinístico.
"""
import argparse
import random
import re
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as tvm
from sklearn.metrics import roc_auc_score

import evaluate as ev
from prepare_data import SEVERITY, get_split, load_meta, load_severity_meta

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
# o GradScaler pula o 1o passo quando detecta overflow em fp16: aviso esperado
warnings.filterwarnings("ignore", message=re.escape("Detected call of `lr_scheduler.step()`"))
GRAY_MEAN, GRAY_STD = 0.449, 0.226  # média dos 3 canais do ImageNet


# ------------------------------ modelos ------------------------------
def gray_conv(conv):
    """Copia uma Conv2d de 3 canais para 1 canal somando os pesos RGB."""
    new = nn.Conv2d(1, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                    conv.dilation, conv.groups, conv.bias is not None)
    with torch.no_grad():
        new.weight.copy_(conv.weight.sum(1, keepdim=True))
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    return new


def build_resnet18():
    m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
    m.conv1 = gray_conv(m.conv1)
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m


def build_efficientnet_b0():
    m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.features[0][0] = gray_conv(m.features[0][0])
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
    return m


def build_mobilenet_v3_small():
    m = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    m.features[0][0] = gray_conv(m.features[0][0])
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
    return m


# mesmos hiperparâmetros (lr, lote, épocas, parada) para todas: comparação justa
MODELS = {"resnet18": build_resnet18,
          "efficientnet_b0": build_efficientnet_b0,
          "mobilenet_v3_small": build_mobilenet_v3_small}


# ------------------------------- dados -------------------------------
def load_images(processed_dir, paths, cache_name=None):
    """Todas as imagens em um tensor uint8 (N, 1, H, W): o dataset cabe na memória.
    Com cache_name, guarda/lê results/features/<pasta>/<cache_name>.npy (mesma
    ideia do cache de features dos clássicos; confere a lista de caminhos)."""
    paths = list(paths)
    if cache_name:
        d = RESULTS / "features" / Path(processed_dir).name
        f_npy, f_paths = d / f"{cache_name}.npy", d / f"{cache_name}_paths.csv"
        if f_npy.exists() and f_paths.exists() and pd.read_csv(f_paths)["path"].tolist() == paths:
            return torch.from_numpy(np.load(f_npy))[:, None]
    imgs = np.stack([cv2.imread(str(Path(processed_dir) / p), cv2.IMREAD_GRAYSCALE) for p in paths])
    if cache_name:
        d.mkdir(parents=True, exist_ok=True)
        np.save(f_npy, imgs)
        pd.DataFrame({"path": paths}).to_csv(f_paths, index=False)
    return torch.from_numpy(imgs)[:, None]


def to_input(x_uint8):
    return (x_uint8.float() / 255.0 - GRAY_MEAN) / GRAY_STD


@torch.no_grad()
def predict_scores(model, X, device, batch=256):
    """score = logit(ataque) - logit(legítimo)."""
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = to_input(X[i:i + batch].to(device, non_blocking=True))
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            lg = model(xb).float()
        out.append((lg[:, 1] - lg[:, 0]).cpu())
    return torch.cat(out).numpy()


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ------------------------------- treino -------------------------------
def train(a, model, Xtr, ytr, Xva, yva, device, log):
    g = torch.Generator().manual_seed(a.seed)
    n_pos = int(ytr.sum())
    w = torch.tensor([len(ytr) / (2 * (len(ytr) - n_pos)), len(ytr) / (2 * n_pos)],
                     dtype=torch.float32, device=device)  # pesos "balanced"
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * int(np.ceil(len(Xtr) / a.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps,
                                                pct_start=0.1, anneal_strategy="cos")
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    ytr_t = torch.from_numpy(ytr).long()

    best = dict(auc=-1, epoch=-1, state=None)
    sem_melhora = 0
    for ep in range(1, a.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        perm = torch.randperm(len(Xtr), generator=g)
        tot, nb = 0.0, 0
        for i in range(0, len(Xtr), a.batch):
            idx = perm[i:i + a.batch]
            xb = to_input(Xtr[idx].to(device, non_blocking=True))
            flip = torch.rand(len(idx), generator=g) < 0.5  # espelhamento horizontal
            xb[flip.to(device)] = xb[flip.to(device)].flip(-1)
            yb = ytr_t[idx].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = crit(model(xb).float(), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot, nb = tot + loss.item(), nb + 1
        auc = roc_auc_score(yva, predict_scores(model, Xva, device))
        dt = time.perf_counter() - t0
        melhor = auc > best["auc"]
        log(f"  época {ep:2d}  perda {tot / nb:.4f}  AUC_val {auc:.5f}  ({dt:.1f}s)"
            + ("  *" if melhor else ""))
        if melhor:
            best = dict(auc=auc, epoch=ep,
                        state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            sem_melhora = 0
        else:
            sem_melhora += 1
            if sem_melhora >= a.patience:
                log(f"  parada antecipada: {a.patience} épocas sem melhorar a AUC_val")
                break
    model.load_state_dict(best["state"])
    return best, ep


def save_run(df, kind, tag):
    d = RESULTS / kind
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / f"{tag}.csv", index=False)


def main(a):
    if a.scenario in ("B", "S") and a.held_out not in ("blur", "noise", "dilate", "print", "elastic"):
        raise SystemExit(f"cenário {a.scenario} exige --held_out <ataque>")
    held = a.held_out if a.scenario in ("B", "S") else "none"
    tag = f"{a.method}_{a.scenario}_{held}_{a.seed}"
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    set_seeds(a.seed)
    print(f"{a.method} | cenário {a.scenario} | held_out={held} | seed={a.seed} | {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    t0 = time.perf_counter()
    meta = load_meta(a.data)
    X_all = load_images(a.data, meta["path"], cache_name="images_uint8")
    row_of = {p: i for i, p in enumerate(meta["path"])}

    def xy(m):
        return X_all[m["path"].map(row_of).values], m["label"].values

    mtr = get_split(meta, "train", a.scenario, a.held_out)
    mva = get_split(meta, "val", a.scenario, a.held_out)
    mte = get_split(meta, "test", a.scenario, a.held_out)
    Xtr, ytr = xy(mtr)
    Xva, yva = xy(mva)
    t_load = time.perf_counter() - t0
    print(f"treino {len(mtr)}  val {len(mva)}  teste {len(mte)}  (imagens lidas em {t_load:.1f}s)",
          flush=True)

    model = MODELS[a.method]().to(device)
    t0 = time.perf_counter()
    best, n_ep = train(a, model, Xtr, ytr, Xva, yva, device, lambda s: print(s, flush=True))
    t_train = time.perf_counter() - t0
    print(f"melhor época {best['epoch']} (AUC_val={best['auc']:.5f}); treino {t_train:.0f}s", flush=True)
    (RESULTS / "models").mkdir(parents=True, exist_ok=True)
    torch.save(best["state"], RESULTS / "models" / f"{tag}.pt")

    # scores: val completa (evaluate.py exclui o reservado do limiar no B) + teste
    mva_full = meta[meta["split"] == "val"].reset_index(drop=True)
    out = []
    for m in (mva_full, mte):
        d = m[["path", "split", "label", "attack"]].copy()
        d["score"] = predict_scores(model, xy(m)[0], device)
        out.append(d)
    scores = pd.concat(out, ignore_index=True)
    (RESULTS / "scores").mkdir(parents=True, exist_ok=True)
    scores.to_csv(RESULTS / "scores" / f"{tag}.csv", index=False)

    res = ev.evaluate(scores, a.method, a.scenario, a.seed,
                      a.held_out if a.scenario in ("B", "S") else None)
    res["held_out"] = held
    save_run(res, "metrics", tag)
    print(res[["attack", "apcer", "bpcer", "accuracy", "f1"]].to_string(index=False))

    save_run(pd.DataFrame([dict(
        method=a.method, scenario=a.scenario, held_out=held, seed=a.seed, data=Path(a.data).name,
        device=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        t_load_s=t_load, t_train_s=t_train, epochs_run=n_ep, best_epoch=best["epoch"],
        auc_val=best["auc"], lr=a.lr, batch=a.batch, max_epochs=a.epochs)]), "timings", tag)

    if a.severity:
        val_scores = scores[scores["split"] == "val"]
        for level in SEVERITY:
            m = load_severity_meta(a.data, level)
            d = m[["path", "split", "label", "attack"]].copy()
            d["score"] = predict_scores(model, load_images(a.data, m["path"], f"images_uint8__sev_{level}"),
                                        device)
            sc = pd.concat([val_scores, d], ignore_index=True)
            stag = f"{a.method}_SEV_{level}_{a.seed}"
            sc.to_csv(RESULTS / "scores" / f"{stag}.csv", index=False)
            r = ev.evaluate(sc, a.method, "SEV", a.seed, level)
            save_run(r, "metrics", stag)
            rr = r.set_index("attack")["apcer"]
            print(f"severidade {level:>5}: APCER geral {rr['ALL']:.3f}  pior caso {rr['WORST_CASE']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=list(MODELS), required=True)
    ap.add_argument("--scenario", choices=["A", "B", "S"], default="A")
    ap.add_argument("--held_out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=None, help="padrão: data/processed_s<seed>")
    ap.add_argument("--severity", action="store_true", help="E4 (só cenário A)")
    ap.add_argument("--epochs", type=int, default=15, help="máximo de épocas")
    ap.add_argument("--patience", type=int, default=4, help="parada antecipada")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--cpu", action="store_true", help="força CPU")
    a = ap.parse_args()
    if a.severity and a.scenario != "A":
        ap.error("--severity só vale com --scenario A")
    if a.data is None:
        a.data = str(ROOT / "data" / f"processed_s{a.seed}")
    main(a)
