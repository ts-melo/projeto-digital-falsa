"""Métodos clássicos (features manuais + classificador) para PAD.

Uso:
    python src/train_classic.py --method baseline_pixel --scenario A --seed 0
    python src/train_classic.py --method lbp_svm --scenario B --held_out blur --seed 0
    python src/train_classic.py --method lbp_svm --scenario S --held_out blur --seed 0
    python src/train_classic.py --method lbp_svm --scenario A --seed 0 --severity

Cenários: A = todos os ataques no treino; B = --held_out fica fora do treino e
da validação; S = treina SÓ com o ataque --held_out (+ legítimas) e testa em
todos (matriz de generalização 5x5, E3). Nos arquivos, a coluna/trecho
"held_out" guarda esse ataque.

--severity (E4, só com o cenário A): além do teste normal, aplica o MESMO modelo
(mesmo limiar da validação) aos testes com ataques em outras intensidades
(prepare_data.py --severity). Cada nível vira uma execução com scenario="SEV" e
held_out=<nível>; as legítimas do teste são as mesmas em todos os níveis.

A semente escolhe também a pasta de dados: data/processed_s<seed>, gerada com
    python src/prepare_data.py --socofing data/raw/SOCOFing/Real --out data/processed_s<seed> --seed <seed>
Assim, sementes diferentes = divisões de sujeitos e sorteios de ataque diferentes.

Métodos disponíveis (ver METHODS):
    baseline_pixel  estatísticas de pixel + Regressão Logística (controle trivial)
    lbp_svm         LBP uniforme (grade 4x4, raios 1/2/3) + SVM RBF
    hog_svm         HOG (células 16x16, blocos 2x2, 9 orientações) + SVM RBF
    gabor_svm       energia de um banco de filtros de Gabor (4 escalas x 8 orientações) + SVM RBF
    lbp_rf          mesmas features LBP + Random Forest (separa feature de classificador)

Saídas:
    results/features/<pasta_dados>/<feature>.npy   cache de features (ordem do metadata.csv)
    results/scores/<method>_<scenario>_<held_out>_<seed>.csv   (val e test)
    results/metrics/<tag>.csv             métricas desta execução (via evaluate.py)
    results/timings/<tag>.csv             tempo de extração, busca e treino
    Um arquivo por execução permite rodar várias em paralelo (e os dois fluxos do
    trabalho não editam o mesmo arquivo). Para juntar tudo em results/metrics.csv
    e results/timings.csv: python src/collect_results.py

Protocolo: StandardScaler, class_weight="balanced", busca de
hiperparâmetros na validação (critério: AUC ROC na validação, independente de
limiar), modelo final treinado só no treino (a validação também fixa o limiar),
score = decision_function (alto = ataque); no Random Forest, que não tem
decision_function, score = probabilidade de ataque (predict_proba).
"""
import argparse
import itertools
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from skimage.feature import hog, local_binary_pattern
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import evaluate as ev
from prepare_data import SEVERITY, get_split, load_image, load_meta, load_severity_meta

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


# ---------------------------- features ----------------------------
def feat_pixel_stats(img):
    """Média, desvio, histograma de 16 bins (normalizado) e energia de gradiente."""
    hist, _ = np.histogram(img, bins=16, range=(0.0, 1.0))
    hist = hist / img.size
    gy, gx = np.gradient(img)
    grad_energy = np.mean(gx ** 2 + gy ** 2)
    return np.concatenate([[img.mean(), img.std()], hist, [grad_energy]])


LBP_CONFIGS = [(8, 1), (16, 2), (24, 3)]  # (P vizinhos, raio R)
LBP_GRID = 4


def feat_lbp(img):
    """Histogramas LBP 'uniform' (rotação-invariante, P+2 bins) por bloco de uma
    grade 4x4, para R = 1, 2, 3. Dimensão: 16 * (10 + 18 + 26) = 864."""
    img8 = (img * 255).astype(np.uint8)
    h, w = img8.shape
    bh, bw = h // LBP_GRID, w // LBP_GRID
    feats = []
    for P, R in LBP_CONFIGS:
        codes = local_binary_pattern(img8, P, R, method="uniform")
        for i in range(LBP_GRID):
            for j in range(LBP_GRID):
                block = codes[i * bh:(i + 1) * bh, j * bw:(j + 1) * bw]
                hist, _ = np.histogram(block, bins=P + 2, range=(0, P + 2))
                feats.append(hist / block.size)
    return np.concatenate(feats)


def feat_hog(img):
    """Histogramas de orientação do gradiente: células 16x16, blocos 2x2 (L2-Hys),
    9 orientações. Em 128x128: 7*7 blocos * 4 células * 9 = 1764 dimensões."""
    return hog(img, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
               block_norm="L2-Hys", feature_vector=True)


# Banco de Gabor: comprimentos de onda (px) em torno do espaçamento das cristas
# (~7-10 px nas imagens 128x128) e 8 orientações (0 a 157,5 graus).
GABOR_LAMBDAS = [4, 6, 8, 12]
GABOR_THETAS = [k * np.pi / 8 for k in range(8)]


def _gabor_bank():
    bank = []
    for lam in GABOR_LAMBDAS:
        sigma = 0.56 * lam  # largura de banda de ~1 oitava
        ks = int(2 * np.ceil(3 * sigma) + 1)
        for th in GABOR_THETAS:
            # par em quadratura (fase 0 e pi/2) -> magnitude independe da fase
            k_re = cv2.getGaborKernel((ks, ks), sigma, th, lam, 0.5, 0, ktype=cv2.CV_32F)
            k_im = cv2.getGaborKernel((ks, ks), sigma, th, lam, 0.5, np.pi / 2, ktype=cv2.CV_32F)
            bank.append((k_re - k_re.mean(), k_im))  # parte real sem componente DC
    return bank


GABOR_BANK = _gabor_bank()


def feat_gabor(img):
    """Média e desvio da magnitude da resposta a cada filtro: 32 filtros * 2 = 64."""
    img = img.astype(np.float32)
    feats = []
    for k_re, k_im in GABOR_BANK:
        re = cv2.filter2D(img, cv2.CV_32F, k_re, borderType=cv2.BORDER_REFLECT)
        im = cv2.filter2D(img, cv2.CV_32F, k_im, borderType=cv2.BORDER_REFLECT)
        mag = np.sqrt(re ** 2 + im ** 2)
        feats += [mag.mean(), mag.std()]
    return np.array(feats)


FEATURES = {"pixel_stats": feat_pixel_stats, "lbp": feat_lbp,
            "hog": feat_hog, "gabor": feat_gabor}


N_JOBS = os.cpu_count()


def _extract(fn, processed_dir, rel_path):
    return fn(load_image(processed_dir, rel_path))


def load_features(name, meta, processed_dir, cache_name=None):
    """Extrai (ou lê do cache) a matriz de features na ordem de meta['path']."""
    # um cache por pasta de dados (os nomes dos arquivos se repetem entre sementes)
    cache_dir = RESULTS / "features" / Path(processed_dir).name
    cache_dir.mkdir(parents=True, exist_ok=True)
    fn = FEATURES[name]
    name = cache_name or name
    f_npy, f_paths = cache_dir / f"{name}.npy", cache_dir / f"{name}_paths.csv"
    if f_npy.exists() and f_paths.exists():
        cached_paths = pd.read_csv(f_paths)["path"].tolist()
        if cached_paths == meta["path"].tolist():
            f_t = cache_dir / f"{name}_time.txt"
            return np.load(f_npy), (float(f_t.read_text()) if f_t.exists() else None)
        print(f"[aviso] cache de '{name}' não bate com metadata.csv; recalculando.")
    t0 = time.perf_counter()
    # paralelo em todos os núcleos: o tempo registrado é de relógio com N_JOBS processos
    X = np.stack(Parallel(n_jobs=N_JOBS, batch_size=64)(
        delayed(_extract)(fn, processed_dir, p) for p in meta["path"]))
    t_extract = time.perf_counter() - t0
    np.save(f_npy, X)
    meta[["path"]].to_csv(f_paths, index=False)
    (cache_dir / f"{name}_time.txt").write_text(f"{t_extract:.3f}")
    print(f"features '{name}': {X.shape}, extraídas em {t_extract:.1f}s")
    return X, t_extract


# --------------------------- classificadores ---------------------------
def make_logreg(seed, C):
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=C, class_weight="balanced", max_iter=5000, random_state=seed))


def make_svm_rbf(seed, C, gamma):
    return make_pipeline(StandardScaler(), SVC(
        kernel="rbf", C=C, gamma=gamma, class_weight="balanced", random_state=seed))


def make_rf(seed, max_features, min_samples_leaf):
    # árvores não precisam de padronização; mantida só por uniformidade (não altera o RF)
    return make_pipeline(StandardScaler(), RandomForestClassifier(
        n_estimators=500, max_features=max_features, min_samples_leaf=min_samples_leaf,
        class_weight="balanced", n_jobs=N_JOBS, random_state=seed))


def score_of(clf, X):
    """Score contínuo, alto = ataque."""
    if hasattr(clf, "decision_function"):
        return clf.decision_function(X)
    return clf.predict_proba(X)[:, 1]


SVM_GRID = {"C": [0.1, 1, 10, 100], "gamma_mult": [0.1, 1, 10]}

METHODS = {
    "baseline_pixel": dict(feature="pixel_stats", model=make_logreg,
                           grid={"C": [0.001, 0.01, 0.1, 1, 10, 100]}),
    # gamma relativo a 1/n_features (features padronizadas => equivale a 'scale')
    "lbp_svm": dict(feature="lbp", model=make_svm_rbf,
                    grid=SVM_GRID),
    "hog_svm": dict(feature="hog", model=make_svm_rbf, grid=SVM_GRID),
    "gabor_svm": dict(feature="gabor", model=make_svm_rbf, grid=SVM_GRID),
    "lbp_rf": dict(feature="lbp", model=make_rf,
                   grid={"max_features": ["sqrt", 0.1], "min_samples_leaf": [1, 5]}),
}


def resolve_params(params, n_features):
    p = dict(params)
    if "gamma_mult" in p:
        p["gamma"] = p.pop("gamma_mult") / n_features
    return p


def grid_search(cfg, Xtr, ytr, Xva, yva, seed):
    keys = list(cfg["grid"])
    best = None
    for values in itertools.product(*(cfg["grid"][k] for k in keys)):
        params = dict(zip(keys, values))
        clf = cfg["model"](seed, **resolve_params(params, Xtr.shape[1])).fit(Xtr, ytr)
        auc = roc_auc_score(yva, score_of(clf, Xva))
        print(f"  {params}  AUC_val={auc:.5f}")
        # empate: fica o primeiro da grade (C e gamma menores = mais regularizado)
        if best is None or auc > best[1]:
            best = (params, auc, clf)
    return best


# ------------------------------- main -------------------------------
def save_run(df, kind, tag):
    """Salva results/<kind>/<tag>.csv (sobrescreve a mesma execução)."""
    d = RESULTS / kind
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / f"{tag}.csv", index=False)


def main(a):
    np.random.seed(a.seed)
    if a.scenario in ("B", "S") and a.held_out not in ("blur", "noise", "dilate", "print", "elastic"):
        raise SystemExit(f"cenário {a.scenario} exige --held_out <ataque>")
    held = a.held_out if a.scenario in ("B", "S") else "none"
    cfg = METHODS[a.method]

    meta = load_meta(a.data)
    X_all, t_extract = load_features(cfg["feature"], meta, a.data)
    row_of = {p: i for i, p in enumerate(meta["path"])}

    def xy(split):
        m = get_split(meta, split, a.scenario, a.held_out)
        return m, X_all[m["path"].map(row_of).values], m["label"].values

    mtr, Xtr, ytr = xy("train")
    mva, Xva, yva = xy("val")
    mte, Xte, _ = xy("test")  # no B o teste contém o ataque reservado

    print(f"{a.method} | cenário {a.scenario} | held_out={held} | seed={a.seed}")
    print(f"treino {len(mtr)}  val {len(mva)}  teste {len(mte)}")
    t0 = time.perf_counter()
    params, auc_val, _ = grid_search(cfg, Xtr, ytr, Xva, yva, a.seed)
    t_search = time.perf_counter() - t0

    t0 = time.perf_counter()
    clf = cfg["model"](a.seed, **resolve_params(params, Xtr.shape[1])).fit(Xtr, ytr)
    t_train = time.perf_counter() - t0
    print(f"melhor: {params} (AUC_val={auc_val:.5f}); treino final {t_train:.2f}s")

    # val completa (inclui o ataque reservado no B; evaluate.py o exclui do limiar)
    mva_full = meta[meta["split"] == "val"].reset_index(drop=True)
    Xva_full = X_all[mva_full["path"].map(row_of).values]
    out = []
    for m, X in [(mva_full, Xva_full), (mte, Xte)]:
        d = m[["path", "split", "label", "attack"]].copy()
        d["score"] = score_of(clf, X)
        out.append(d)
    scores = pd.concat(out, ignore_index=True)

    tag = f"{a.method}_{a.scenario}_{held}_{a.seed}"
    sc_path = RESULTS / "scores" / f"{tag}.csv"
    sc_path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(sc_path, index=False)

    res = ev.evaluate(scores, a.method, a.scenario, a.seed,
                      a.held_out if a.scenario in ("B", "S") else None)
    res["held_out"] = held
    save_run(res, "metrics", tag)
    print(res[["attack", "apcer", "bpcer", "accuracy", "f1"]].to_string(index=False))

    timing = pd.DataFrame([dict(method=a.method, scenario=a.scenario, held_out=held,
                                seed=a.seed, data=Path(a.data).name,
                                feature=cfg["feature"], n_jobs_extract=N_JOBS,
                                t_extract_s=t_extract, t_search_s=t_search,
                                t_train_final_s=t_train, best_params=str(params),
                                auc_val=auc_val)])
    save_run(timing, "timings", tag)

    if a.severity:
        run_severity(a, cfg, clf, scores[scores["split"] == "val"])


def run_severity(a, cfg, clf, val_scores):
    """E4: mesmo modelo e mesmo limiar (val), teste com ataques em cada intensidade."""
    for level in SEVERITY:
        m = load_severity_meta(a.data, level)
        X, _ = load_features(cfg["feature"], m, a.data, cache_name=f"{cfg['feature']}__sev_{level}")
        d = m[["path", "split", "label", "attack"]].copy()
        d["score"] = score_of(clf, X)
        scores = pd.concat([val_scores, d], ignore_index=True)
        tag = f"{a.method}_SEV_{level}_{a.seed}"
        scores.to_csv(RESULTS / "scores" / f"{tag}.csv", index=False)
        res = ev.evaluate(scores, a.method, "SEV", a.seed, level)
        save_run(res, "metrics", tag)
        r = res.set_index("attack")["apcer"]
        print(f"severidade {level:>5}: APCER geral {r['ALL']:.3f}  pior caso {r['WORST_CASE']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=list(METHODS), required=True)
    ap.add_argument("--scenario", choices=["A", "B", "S"], default="A")
    ap.add_argument("--held_out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--severity", action="store_true",
                    help="E4: avalia também nos testes de severidade (só cenário A)")
    ap.add_argument("--data", default=None,
                    help="pasta de dados; padrão: data/processed_s<seed>")
    a = ap.parse_args()
    if a.severity and a.scenario != "A":
        ap.error("--severity só vale com --scenario A")
    if a.data is None:
        a.data = str(ROOT / "data" / f"processed_s{a.seed}")
    main(a)
