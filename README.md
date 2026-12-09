# Detecção de Ataques de Apresentação em Impressões Digitais (PAD)

Comparação de métodos clássicos e de deep learning para distinguir digitais
legítimas de falsas, em dois cenários: ataques conhecidos (A) e ataque
reservado só para o teste (B).

## Instalação
    pip install -r requirements.txt

## Dados
Base de dados: **SOCOFing** (Sokoto Coventry Fingerprint Dataset), usada só
a pasta `Real/` (6000 digitais legítimas de 600 pessoas).

- Download: https://www.kaggle.com/datasets/ruizgara/socofing
- Artigo: Shehu et al., *Sokoto Coventry Fingerprint Dataset*, arXiv:1807.10609
  (https://arxiv.org/abs/1807.10609)

Baixe e coloque a pasta `Real/` em `data/raw/SOCOFing/Real`.

Gere uma versão dos dados por semente (0, 1 e 2). Cada semente muda a divisão
de sujeitos em treino/validação/teste e o sorteio dos ataques:

    python src/prepare_data.py --socofing data/raw/SOCOFing/Real --out data/processed_s0 --seed 0
    python src/prepare_data.py --socofing data/raw/SOCOFing/Real --out data/processed_s1 --seed 1
    python src/prepare_data.py --socofing data/raw/SOCOFing/Real --out data/processed_s2 --seed 2

Os scripts de treino usam automaticamente `data/processed_s<seed>`.

Para o experimento de severidade (E4), gere também os testes com ataques em
4 intensidades (sutil x0.25, leve x0.5, medio x1 = treino, forte x1.5):

    python src/prepare_data.py --socofing data/raw/SOCOFing/Real --out data/processed_s0 --seed 0 --severity
    (idem para s1 e s2)

Isso cria `data/processed_s<seed>/metadata_sev_<nivel>.csv` (só o teste: mesmas
legítimas, ataques refeitos das mesmas digitais com a intensidade escalada) e as
imagens em `sev_<nivel>/`. Os caminhos do CSV são relativos à pasta da semente.
Para avaliar outro modelo (ex.: CNN): treinar no cenário A, salvar os scores
da validação + de cada `metadata_sev_<nivel>.csv` e avaliar com
`scenario="SEV"`, `held_out=<nivel>` (o limiar continua vindo da validação).

**Os ataques são transformações de imagem (sintéticas), não ataques físicos.**

A moldura das fotos do SOCOFing é cortada antes dos ataques (`read_raw` em
`prepare_data.py`). Para conferir que a borda não virou atalho:

    python src/check_border.py --seeds 0 1 2
    python src/show_examples.py --seed 0   # figuras em results/figures/

## Métodos clássicos

### Tudo de uma vez

O `src/run_all.py` roda os 8 métodos: os 5 clássicos (`src/train_classic.py`) e
as 3 CNNs (`src/train_cnn.py`: `resnet18`, `efficientnet_b0`,
`mobilenet_v3_small`). Gera os dados que faltarem, os experimentos E1 (A),
E2 (B), E3 (S) e E4 (severidade), e os resumos.

    python src/run_all.py              # o que ainda não foi rodado (família all)
    python src/run_all.py --dry_run    # só mostra o que faria
    python src/run_all.py --family classic --jobs 4
    python src/run_all.py --family cnn
    python src/run_all.py --steps A SEV --methods mobilenet_v3_small --seeds 0

Os clássicos rodam em paralelo (`--jobs`). As CNNs usam a placa de vídeo e
rodam depois, uma de cada vez (`--gpu_jobs`, padrão 1). `--family` é
`classic`, `cnn` ou `all` (padrão). `--methods` aceita qualquer um dos 8
nomes; se `--family` não for `all`, só correm os métodos dessa família.
Rodadas que já têm `results/metrics/<tag>.csv` são puladas (dá para
interromper e continuar); `--force` refaz. Logs em `results/logs/<tag>.log`.
Só os clássicos (`--family classic`), do zero, são as 225 rodadas e levam
por volta de 1 hora num notebook de 8 núcleos. As CNNs ficam em sequência.

### Uma rodada por vez

    python src/train_classic.py --method baseline_pixel --scenario A --seed 0
    python src/train_classic.py --method lbp_svm --scenario B --held_out blur --seed 0

Cada execução salva `results/metrics/<tag>.csv` e `results/timings/<tag>.csv`
(dá para rodar várias em paralelo). Para juntar e resumir:

    python src/collect_results.py      # -> results/metrics.csv, results/timings.csv
    python src/summarize_B.py          # -> results/tables/B_*.csv (degradação B - A)
    python src/summarize_S.py          # -> matriz 5x5 (E3): tabelas e results/figures/S_matriz_generalizacao.png
    python src/summarize_SEV.py        # -> severidade (E4): tabelas e results/figures/SEV_curvas.png

Severidade (E4) para os clássicos: rodar o cenário A com `--severity`

    python src/train_classic.py --method lbp_svm --scenario A --seed 0 --severity

## Deep learning (CNNs)

    python src/train_cnn.py --method resnet18 --scenario A --seed 0 --severity
    python src/train_cnn.py --method resnet18 --scenario B --held_out blur --seed 0

Mesmos cenários, saídas e avaliação dos clássicos. Usa a placa de vídeo se o
PyTorch tiver suporte a CUDA (`torch.cuda.is_available()`); `--cpu` força o
processador. Os pesos do melhor modelo ficam em `results/models/<tag>.pt`.
Esses três métodos também entram no `src/run_all.py` (`--family cnn`, ou
`--methods` com `resnet18`, `efficientnet_b0` e `mobilenet_v3_small`).

## Tabelas e figuras finais (relatório)

    python src/collect_results.py && python src/make_figures.py

Gera `results/final/`: `tabelas.md` (todas as tabelas, decimal com vírgula,
prontas para o relatório), as tabelas em .csv e as figuras 1-6 (matrizes de
confusão, A x B, matrizes 5x5, severidade, ataques aceitos e custo x
generalização). Lê qualquer método que estiver em `results/metrics.csv`: as
CNNs entram sozinhas. Para nome e cor fixos, acrescente o método em `METODOS`
no início de `make_figures.py` (já há `resnet18`, `efficientnet_b0` e
`mobilenet_v3_small`). Tempo de treino: colunas `t_*_s` de `results/timings/<tag>.csv`.

## Avaliação
    python src/evaluate.py scores.csv --method <nome> --scenario A --seed 0
    python src/evaluate.py scores.csv --method <nome> --scenario B --held_out blur --seed 0
    python src/evaluate.py scores.csv --method <nome> --scenario SEV --held_out leve --seed 0
