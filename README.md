# Detecção de Ataques de Apresentação em Impressões Digitais (PAD)

Comparação de métodos clássicos e de deep learning para distinguir digitais
legítimas de falsas, em dois cenários: ataques conhecidos (A) e ataque
reservado só para o teste (B).

## Instalação
    pip install -r requirements.txt

## Dados
Baixe o SOCOFing e coloque a pasta `Real/` em `data/raw/SOCOFing/Real`.

    python src/prepare_data.py --socofing data/raw/SOCOFing/Real --out data/processed --seed 0

**Os ataques são transformações de imagem (sintéticas), não ataques físicos.**

## Avaliação
    python src/evaluate.py scores.csv --method <nome> --scenario A --seed 0
    python src/evaluate.py scores.csv --method <nome> --scenario B --held_out blur --seed 0
