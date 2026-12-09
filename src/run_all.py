"""Roda todos os experimentos (clássicos e CNNs) de uma vez (E1-E4).

Uso (na raiz do projeto):
    python src/run_all.py                    # tudo o que ainda não foi rodado
    python src/run_all.py --dry_run          # só mostra o que faria
    python src/run_all.py --steps A SEV      # só alguns experimentos
    python src/run_all.py --methods lbp_svm --seeds 0 --force   # refaz mesmo se já existe
    python src/run_all.py --family cnn --seeds 0                # só as CNNs
    python src/run_all.py --jobs 4           # clássicos em paralelo
    python src/run_all.py --gpu_jobs 1       # CNNs ao mesmo tempo (padrão: 1)

Etapas, na ordem:
    1. dados: gera data/processed_s<seed> e os testes de severidade, se faltarem
    2. cache: extrai as features dos clássicos e as imagens das CNNs antes
       (evita duas rodadas escrevendo o mesmo arquivo de cache ao mesmo tempo)
    3. rodadas: A (+ severidade, E1 e E4), B (E2, 5 ataques reservados) e
       S (E3, 5 ataques de treino), para cada método e semente.
       Primeiro os clássicos, em paralelo (--jobs); depois as CNNs, uma por
       vez na placa de vídeo (--gpu_jobs, padrão 1).
    4. resumos: collect_results, summarize_B, summarize_S, summarize_SEV e
       make_figures (tabelas e figuras finais em results/final/)

Métodos clássicos (src/train_classic.py): baseline_pixel, lbp_svm, lbp_rf,
hog_svm, gabor_svm. CNNs (src/train_cnn.py): resnet18, efficientnet_b0,
mobilenet_v3_small. --family escolhe classic, cnn ou all (padrão). --methods
aceita qualquer um desses 8 nomes; com --family diferente de all, só entram
os que pertencem à família.

Uma rodada cujo arquivo results/metrics/<tag>.csv já existe é pulada (a não
ser com --force): dá para interromper e continuar depois. O log de cada
rodada fica em results/logs/<tag>.log. Funciona no Windows, Linux e macOS.
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC, RESULTS = ROOT / "src", ROOT / "results"
sys.path.insert(0, str(SRC))

from prepare_data import ATTACKS, SEVERITY  # noqa: E402

CLASSIC = ("baseline_pixel", "lbp_svm", "lbp_rf", "hog_svm", "gabor_svm")
CNN = ("resnet18", "efficientnet_b0", "mobilenet_v3_small")
METHODS = CLASSIC + CNN
FAMILIES = {"classic": CLASSIC, "cnn": CNN, "all": METHODS}
STEPS = ["A", "SEV", "B", "S"]


def data_dir(seed):
    return ROOT / "data" / f"processed_s{seed}"


def run_cmd(cmd, log=None):
    """Roda um comando python; devolve (ok, segundos)."""
    t0 = time.perf_counter()
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if log is None:
        ok = subprocess.run(cmd, cwd=ROOT, env=env).returncode == 0
    else:
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "w", encoding="utf-8") as f:
            ok = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f,
                                stderr=subprocess.STDOUT).returncode == 0
    return ok, time.perf_counter() - t0


def step_data(a):
    raw = ROOT / "data" / "raw" / "SOCOFing" / "Real"
    for s in a.seeds:
        d = data_dir(s)
        base = [sys.executable, "src/prepare_data.py", "--socofing", str(raw),
                "--out", str(d), "--seed", str(s)]
        if not (d / "metadata.csv").exists():
            print(f"[dados] gerando {d.name}")
            if not a.dry_run and not run_cmd(base)[0]:
                raise SystemExit(f"falha ao gerar {d.name}")
        if "SEV" in a.steps and not all((d / f"metadata_sev_{n}.csv").exists() for n in SEVERITY):
            print(f"[dados] gerando testes de severidade em {d.name}")
            if not a.dry_run and not run_cmd(base + ["--severity"])[0]:
                raise SystemExit(f"falha na severidade de {d.name}")


def step_cache(a, runs):
    """Extrai features (clássicos) e imagens (CNNs) antes das rodadas paralelas."""
    from prepare_data import load_meta, load_severity_meta

    classic = [r for r in runs if r["method"] in CLASSIC]
    if classic:
        import train_classic as tc
        pares = sorted({(r["seed"], tc.METHODS[r["method"]]["feature"]) for r in classic})
        sev = any(r["severity"] for r in classic)
        for seed, feat in pares:
            d = str(data_dir(seed))
            print(f"[cache] {feat} s{seed}" + (" (+ severidade)" if sev else ""))
            if a.dry_run:
                continue
            tc.load_features(feat, load_meta(d), d)
            if sev:
                for n in SEVERITY:
                    tc.load_features(feat, load_severity_meta(d, n), d,
                                     cache_name=f"{feat}__sev_{n}")

    cnn = [r for r in runs if r["method"] in CNN]
    if not cnn:
        return
    # images_uint8 no dataset; images_uint8__sev_<nivel> na severidade.
    # Mesmo com --gpu_jobs 1, gravar antes evita duas rodadas no mesmo .npy.
    seeds = sorted({r["seed"] for r in cnn})
    sev = any(r["severity"] for r in cnn)
    if not a.dry_run:
        from train_cnn import load_images
    for seed in seeds:
        d = str(data_dir(seed))
        print(f"[cache] imagens s{seed}" + (" (+ severidade)" if sev else ""))
        if a.dry_run:
            continue
        meta = load_meta(d)
        load_images(d, meta["path"], cache_name="images_uint8")
        if sev:
            for n in SEVERITY:
                m = load_severity_meta(d, n)
                load_images(d, m["path"], cache_name=f"images_uint8__sev_{n}")


def plan_runs(a):
    """Lista de rodadas (dict) a fazer, já sem as que existem."""
    runs = []
    for m in a.methods:
        for s in a.seeds:
            if "A" in a.steps or "SEV" in a.steps:
                tags = [f"{m}_A_none_{s}"]
                if "SEV" in a.steps:
                    tags += [f"{m}_SEV_{n}_{s}" for n in SEVERITY]
                runs.append(dict(method=m, seed=s, scenario="A", held_out=None,
                                 severity="SEV" in a.steps, tags=tags))
            for sc in ("B", "S"):
                if sc in a.steps:
                    for atk in ATTACKS:
                        runs.append(dict(method=m, seed=s, scenario=sc, held_out=atk,
                                         severity=False, tags=[f"{m}_{sc}_{atk}_{s}"]))
    if not a.force:
        runs = [r for r in runs
                if not all((RESULTS / "metrics" / f"{t}.csv").exists() for t in r["tags"])]
    return runs


def command(r):
    script = "src/train_cnn.py" if r["method"] in CNN else "src/train_classic.py"
    c = [sys.executable, script, "--method", r["method"],
         "--scenario", r["scenario"], "--seed", str(r["seed"])]
    if r["held_out"]:
        c += ["--held_out", r["held_out"]]
    if r["severity"]:
        c += ["--severity"]
    return c


def _executar(runs, jobs):
    """Roda um lote de subprocessos; devolve as tags que falharam."""
    falhas = []
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        fut = {ex.submit(run_cmd, command(r), RESULTS / "logs" / f"{r['tags'][0]}.log"): r
               for r in runs}
        for i, f in enumerate(as_completed(fut), 1):
            r, (ok, dt) = fut[f], f.result()
            print(f"   [{i}/{len(runs)}] {'ok   ' if ok else 'FALHA'} {r['tags'][0]} ({dt:.0f}s)",
                  flush=True)
            if not ok:
                falhas.append(r["tags"][0])
    return falhas


def step_runs(a, runs):
    if not runs:
        print("[rodadas] nada a fazer (tudo já existe; use --force para refazer)")
        return []
    classic = [r for r in runs if r["method"] in CLASSIC]
    cnn = [r for r in runs if r["method"] in CNN]
    modo_cnn = "em sequência" if a.gpu_jobs == 1 else f"{a.gpu_jobs} em paralelo"
    partes = []
    if classic:
        partes.append(f"{len(classic)} clássicas ({a.jobs} em paralelo)")
    if cnn:
        partes.append(f"{len(cnn)} CNN ({modo_cnn})")
    print("[rodadas] " + ", ".join(partes))
    if a.dry_run:
        for r in classic + cnn:
            print("   ", " ".join(command(r)[1:]))
        return []
    falhas, t0 = [], time.perf_counter()
    if classic:
        print(f"[rodadas] clássicos: {len(classic)}, {a.jobs} em paralelo", flush=True)
        falhas += _executar(classic, a.jobs)
    if cnn:
        print(f"[rodadas] CNNs: {len(cnn)}, {modo_cnn}", flush=True)
        falhas += _executar(cnn, a.gpu_jobs)
    print(f"[rodadas] terminadas em {time.perf_counter() - t0:.0f}s")
    return falhas


def step_summaries(a):
    scripts = ["collect_results.py"]
    m = RESULTS / "metrics"
    tem = lambda sc: any(m.glob(f"*_{sc}_*.csv"))  # noqa: E731
    if tem("B") and tem("A"):
        scripts.append("summarize_B.py")
    if tem("S"):
        scripts.append("summarize_S.py")
    if tem("SEV"):
        scripts.append("summarize_SEV.py")
    scripts.append("make_figures.py")  # tabelas e figuras finais em results/final/
    for sc in scripts:
        print(f"[resumo] {sc}")
        if not a.dry_run and not run_cmd([sys.executable, f"src/{sc}"],
                                         RESULTS / "logs" / f"{Path(sc).stem}.log")[0]:
            print(f"   FALHA em {sc} (ver results/logs/{Path(sc).stem}.log)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", nargs="+", choices=STEPS, default=STEPS,
                    help="A = E1, SEV = E4 (usa o modelo do A), B = E2, S = E3")
    ap.add_argument("--family", choices=list(FAMILIES), default="all",
                    help="classic, cnn ou all (padrão). Restringe --methods")
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=None,
                    help="um ou mais dos 8 métodos (padrão: a família inteira)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=max(1, min(6, (os.cpu_count() or 2) // 2)),
                    help="clássicos em paralelo")
    ap.add_argument("--gpu_jobs", type=int, default=1,
                    help="CNNs ao mesmo tempo (padrão 1: uma placa de vídeo)")
    ap.add_argument("--force", action="store_true", help="refaz rodadas que já existem")
    ap.add_argument("--dry_run", action="store_true", help="só mostra o que faria")
    a = ap.parse_args()
    if a.jobs < 1 or a.gpu_jobs < 1:
        ap.error("--jobs e --gpu_jobs precisam ser pelo menos 1")
    familia = FAMILIES[a.family]
    if a.methods is None:
        a.methods = list(familia)
    else:
        fora = [m for m in a.methods if m not in familia]
        a.methods = [m for m in a.methods if m in familia]
        if fora:
            print(f"[aviso] ignorados (--family {a.family}): {', '.join(fora)}")
        if not a.methods:
            ap.error(f"nenhum método pedido pertence a --family {a.family}")

    t0 = time.perf_counter()
    step_data(a)
    runs = plan_runs(a)
    if runs:
        step_cache(a, runs)
    falhas = step_runs(a, runs)
    step_summaries(a)
    print(f"\nfim em {time.perf_counter() - t0:.0f}s")
    if falhas:
        print("rodadas com FALHA (ver results/logs/<tag>.log):", ", ".join(falhas))
        sys.exit(1)


if __name__ == "__main__":
    main()
