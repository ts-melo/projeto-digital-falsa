# Detecção de Ataques de Apresentação em Impressões Digitais (PAD)

Comparação de métodos clássicos e de deep learning para distinguir digitais
legítimas de falsas, em dois cenários: ataques conhecidos (A) e ataque
reservado só para o teste (B).

## Instalação
    pip install -r requirements.txt

## Dados
Baixe o SOCOFing e coloque a pasta `Real/` em `data/raw/SOCOFing/Real`.

Gere uma versão dos dados por semente (0, 1 e 2). Cada semente muda a divisão
de sujeitos em treino/validação/teste e o sorteio dos ataques:

    python src/prepare_data.py --socofing data/raw/SOCOFing/Real --out data/processed_s0 --seed 0
    python src/prepare_data.py --socofing data/raw/SOCOFing/Real --out data/processed_s1 --seed 1
    python src/prepare_data.py --socofing data/raw/SOCOFing/Real --out data/processed_s2 --seed 2

Os scripts de treino usam automaticamente `data/processed_s<seed>`.

**Os ataques são transformações de imagem (sintéticas), não ataques físicos.**

A moldura das fotos do SOCOFing é cortada antes dos ataques (`read_raw` em
`prepare_data.py`). Para conferir que a borda não virou atalho:

    python src/check_border.py --seeds 0 1 2
    python src/show_examples.py --seed 0   # figuras em results/figures/

## Métodos clássicos

    python src/train_classic.py --method baseline_pixel --scenario A --seed 0
    python src/train_classic.py --method lbp_svm --scenario B --held_out blur --seed 0

Cada execução salva `results/metrics/<tag>.csv` e `results/timings/<tag>.csv`
(dá para rodar várias em paralelo). Para juntar e resumir:

    python src/collect_results.py      # -> results/metrics.csv, results/timings.csv
    python src/summarize_B.py          # -> results/tables/B_*.csv (degradação B - A)
    python src/summarize_S.py          # -> matriz 5x5 (E3): tabelas e results/figures/S_matriz_generalizacao.png

## Avaliação
    python src/evaluate.py scores.csv --method <nome> --scenario A --seed 0
    python src/evaluate.py scores.csv --method <nome> --scenario B --held_out blur --seed 0
