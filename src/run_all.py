"""Roda todos os experimentos dos métodos clássicos de uma vez (E1-E4).

Uso (na raiz do projeto):
    python src/run_all.py                    # tudo o que ainda não foi rodado
    python src/run_all.py --dry_run          # só mostra o que faria
    python src/run_all.py --steps A SEV      # só alguns experimentos
    python src/run_all.py --methods lbp_svm --seeds 0 --force   # refaz mesmo se já existe
    python src/run_all.py --jobs 4           # quantas rodadas em paralelo

Etapas, na ordem:
    1. dados: gera data/processed_s<seed> e os testes de severidade, se faltarem
    2. cache: extrai as features antes (evita duas rodadas paralelas escrevendo
       o mesmo arquivo de cache ao mesmo tempo)
    3. rodadas: A (+ severidade, E1 e E4), B (E2, 5 ataques reservados) e
       S (E3, 5 ataques de treino), para cada método e semente
    4. resumos: collect_results, summarize_B, summarize_S, summarize_SEV e
       make_figures (tabelas e figuras finais em results/final/)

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

METHODS = ["baseline_pixel", "lbp_svm", "lbp_rf", "hog_svm", "gabor_svm"]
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
    """Extrai as features uma vez por (semente, feature) antes do paralelo."""
    import train_classic as tc
    from prepare_data import load_meta, load_severity_meta
    pares = sorted({(r["seed"], tc.METHODS[r["method"]]["feature"]) for r in runs})
    sev = any(r["severity"] for r in runs)
    for seed, feat in pares:
        d = str(data_dir(seed))
        print(f"[cache] {feat} s{seed}" + (" (+ severidade)" if sev else ""))
        if a.dry_run:
            continue
        tc.load_features(feat, load_meta(d), d)
        if sev:
            for n in SEVERITY:
                tc.load_features(feat, load_severity_meta(d, n), d, cache_name=f"{feat}__sev_{n}")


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
    c = [sys.executable, "src/train_classic.py", "--method", r["method"],
         "--scenario", r["scenario"], "--seed", str(r["seed"])]
    if r["held_out"]:
        c += ["--held_out", r["held_out"]]
    if r["severity"]:
        c += ["--severity"]
    return c


def step_runs(a, runs):
    if not runs:
        print("[rodadas] nada a fazer (tudo já existe; use --force para refazer)")
        return []
    print(f"[rodadas] {len(runs)} rodadas, {a.jobs} em paralelo")
    if a.dry_run:
        for r in runs:
            print("   ", " ".join(command(r)[1:]))
        return []
    falhas, t0 = [], time.perf_counter()
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        fut = {ex.submit(run_cmd, command(r), RESULTS / "logs" / f"{r['tags'][0]}.log"): r
               for r in runs}
        for i, f in enumerate(as_completed(fut), 1):
            r, (ok, dt) = fut[f], f.result()
            print(f"   [{i}/{len(runs)}] {'ok   ' if ok else 'FALHA'} {r['tags'][0]} ({dt:.0f}s)",
                  flush=True)
            if not ok:
                falhas.append(r["tags"][0])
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
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=max(1, min(6, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--force", action="store_true", help="refaz rodadas que já existem")
    ap.add_argument("--dry_run", action="store_true", help="só mostra o que faria")
    a = ap.parse_args()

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
