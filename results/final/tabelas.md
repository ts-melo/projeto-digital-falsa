# Tabelas finais

Valores em %, média ± desvio padrão entre sementes. Limiar fixado na validação para BPCER = 5%.


## Tabela 1 - Cenário A (ataques conhecidos): desempenho geral

| método | família | sementes | APCER | BPCER | acurácia | F1 | pior caso (APCER) | tempo de treino (s) |
|---|---|---|---|---|---|---|---|---|
| Baseline (pixel) | controle | 3 | 2,4 ± 0,6 | 5,3 ± 1,8 | 96,1 ± 1,1 | 96,2 ± 1,1 | 8,5 ± 1,7 | 11 |
| LBP + SVM | clássico | 3 | 0,1 ± 0,1 | 5,8 ± 2,2 | 97,1 ± 1,1 | 97,2 ± 1,0 | 0,4 ± 0,6 | 174 |
| LBP + RF | clássico | 3 | 0,2 ± 0,2 | 4,7 ± 3,2 | 97,5 ± 1,5 | 97,6 ± 1,4 | 0,7 ± 0,6 | 100 |
| HOG + SVM | clássico | 3 | 1,0 ± 0,1 | 6,1 ± 0,5 | 96,4 ± 0,2 | 96,5 ± 0,2 | 4,1 ± 0,6 | 207 |
| Gabor + SVM | clássico | 3 | 2,4 ± 1,4 | 6,0 ± 2,6 | 95,8 ± 0,6 | 95,9 ± 0,5 | 6,3 ± 4,5 | 54 |
| ResNet18 | deep | 3 | 0,1 ± 0,1 | 5,2 ± 0,5 | 97,3 ± 0,2 | 97,4 ± 0,2 | 0,7 ± 0,6 | 55 |
| EfficientNet-B0 | deep | 3 | 0,1 ± 0,1 | 6,0 ± 1,4 | 97,0 ± 0,7 | 97,1 ± 0,7 | 0,4 ± 0,6 | 62 |
| MobileNetV3-Small | deep | 3 | 0,1 ± 0,3 | 5,9 ± 2,5 | 97,0 ± 1,2 | 97,1 ± 1,1 | 0,7 ± 1,3 | 35 |

Pior caso = maior APCER entre os 5 ataques (ISO/IEC 30107-3). Tempo de treino (média das sementes): clássicos = extração de features + busca de hiperparâmetros + treino final, no processador e com outras rodadas em paralelo; CNNs = leitura das imagens + ajuste fino com escolha da época, na placa de vídeo, uma rodada por vez. Os ambientes diferem: os tempos são só indicativos.

## Tabela 2 - Cenário A: APCER por tipo de ataque

| método | blur | noise | dilate | print | elastic |
|---|---|---|---|---|---|
| Baseline (pixel) | 0,4 ± 0,6 | 1,1 ± 1,1 | 1,9 ± 1,7 | 0,4 ± 0,6 | 8,5 ± 1,7 |
| LBP + SVM | 0,0 ± 0,0 | 0,0 ± 0,0 | 0,4 ± 0,6 | 0,0 ± 0,0 | 0,0 ± 0,0 |
| LBP + RF | 0,0 ± 0,0 | 0,0 ± 0,0 | 0,4 ± 0,6 | 0,4 ± 0,6 | 0,4 ± 0,6 |
| HOG + SVM | 0,0 ± 0,0 | 0,0 ± 0,0 | 1,1 ± 0,0 | 0,0 ± 0,0 | 4,1 ± 0,6 |
| Gabor + SVM | 0,0 ± 0,0 | 4,8 ± 2,3 | 0,7 ± 1,3 | 0,4 ± 0,6 | 5,9 ± 4,6 |
| ResNet18 | 0,0 ± 0,0 | 0,0 ± 0,0 | 0,7 ± 0,6 | 0,0 ± 0,0 | 0,0 ± 0,0 |
| EfficientNet-B0 | 0,0 ± 0,0 | 0,0 ± 0,0 | 0,4 ± 0,6 | 0,0 ± 0,0 | 0,0 ± 0,0 |
| MobileNetV3-Small | 0,0 ± 0,0 | 0,0 ± 0,0 | 0,7 ± 1,3 | 0,0 ± 0,0 | 0,0 ± 0,0 |

## Tabela 3 - Cenário B (leave-one-attack-out): resumo

| método | APCER (teste todo) | BPCER | pior caso | APCER no reservado (média dos 5) | degradação média (p.p.) |
|---|---|---|---|---|---|
| Baseline (pixel) | 4,7 ± 2,1 | 5,4 ± 2,0 | 18,7 ± 12,0 | 16,6 ± 3,6 | 14,1 ± 4,2 |
| LBP + SVM | 1,9 ± 3,7 | 5,8 ± 2,2 | 9,2 ± 18,7 | 9,0 ± 3,8 | 9,0 ± 3,7 |
| LBP + RF | 4,3 ± 5,8 | 4,5 ± 2,2 | 20,8 ± 28,6 | 20,7 ± 11,3 | 20,4 ± 11,1 |
| HOG + SVM | 3,9 ± 4,5 | 6,2 ± 1,3 | 17,4 ± 22,6 | 15,0 ± 4,7 | 13,9 ± 4,8 |
| Gabor + SVM | 9,3 ± 6,7 | 6,5 ± 2,0 | 41,0 ± 34,4 | 39,1 ± 4,6 | 36,7 ± 3,7 |
| ResNet18 | 1,5 ± 3,1 | 5,3 ± 1,4 | 7,3 ± 15,3 | 7,1 ± 5,2 | 7,0 ± 5,1 |
| EfficientNet-B0 | 1,5 ± 2,5 | 5,4 ± 1,4 | 7,6 ± 12,4 | 7,3 ± 4,6 | 7,3 ± 4,6 |
| MobileNetV3-Small | 3,6 ± 4,1 | 6,6 ± 2,3 | 17,3 ± 20,3 | 17,0 ± 8,9 | 16,8 ± 9,0 |

Cada linha resume 5 rodadas (uma por ataque reservado) x sementes. Degradação = APCER no ataque quando reservado (B) - APCER no mesmo ataque quando visto (A), em pontos percentuais.

## Tabela 4 - Cenário B: APCER no ataque reservado (não visto no treino)

| método | blur | noise | dilate | print | elastic |
|---|---|---|---|---|---|
| Baseline (pixel) | 5,9 ± 6,5 | 14,4 ± 2,2 | 31,1 ± 13,9 | 0,7 ± 0,6 | 30,7 ± 2,6 |
| LBP + SVM | 0,0 ± 0,0 | 0,0 ± 0,0 | 0,4 ± 0,6 | 1,9 ± 2,3 | 43,0 ± 17,2 |
| LBP + RF | 0,0 ± 0,0 | 49,6 ± 41,0 | 5,9 ± 6,1 | 0,4 ± 0,6 | 47,4 ± 12,3 |
| HOG + SVM | 0,0 ± 0,0 | 0,4 ± 0,6 | 38,5 ± 39,5 | 1,9 ± 3,2 | 34,1 ± 14,8 |
| Gabor + SVM | 0,0 ± 0,0 | 80,7 ± 11,3 | 40,4 ± 11,8 | 0,4 ± 0,6 | 74,1 ± 7,1 |
| ResNet18 | 0,0 ± 0,0 | 20,4 ± 31,5 | 4,4 ± 7,7 | 0,0 ± 0,0 | 10,7 ± 13,0 |
| EfficientNet-B0 | 0,0 ± 0,0 | 15,9 ± 20,4 | 3,0 ± 2,8 | 0,0 ± 0,0 | 17,8 ± 14,4 |
| MobileNetV3-Small | 0,0 ± 0,0 | 40,0 ± 17,6 | 20,0 ± 29,8 | 0,4 ± 0,6 | 24,4 ± 1,9 |

Coluna = ataque que ficou fora do treino e da validação.

## Tabela 5 - Degradação por ataque: APCER_B - APCER_A (p.p.)

| método | blur | noise | dilate | print | elastic |
|---|---|---|---|---|---|
| Baseline (pixel) | 5,6 ± 6,8 | 13,3 ± 3,3 | 29,3 ± 15,4 | 0,4 ± 0,6 | 22,2 ± 3,3 |
| LBP + SVM | 0,0 ± 0,0 | 0,0 ± 0,0 | 0,0 ± 0,0 | 1,9 ± 2,3 | 43,0 ± 17,2 |
| LBP + RF | 0,0 ± 0,0 | 49,6 ± 41,0 | 5,6 ± 5,6 | 0,0 ± 0,0 | 47,0 ± 11,8 |
| HOG + SVM | 0,0 ± 0,0 | 0,4 ± 0,6 | 37,4 ± 39,5 | 1,9 ± 3,2 | 30,0 ± 14,2 |
| Gabor + SVM | 0,0 ± 0,0 | 75,9 ± 11,9 | 39,6 ± 11,7 | 0,0 ± 0,0 | 68,1 ± 2,6 |
| ResNet18 | 0,0 ± 0,0 | 20,4 ± 31,5 | 3,7 ± 7,4 | 0,0 ± 0,0 | 10,7 ± 13,0 |
| EfficientNet-B0 | 0,0 ± 0,0 | 15,9 ± 20,4 | 2,6 ± 2,3 | 0,0 ± 0,0 | 17,8 ± 14,4 |
| MobileNetV3-Small | 0,0 ± 0,0 | 40,0 ± 17,6 | 19,3 ± 30,5 | 0,4 ± 0,6 | 24,4 ± 1,9 |

## Tabela 6 - E3, matriz de generalização: treina com UM ataque, testa em todos

| método | sementes | diagonal (ataque visto) | fora da diagonal (outros ataques) |
|---|---|---|---|
| Baseline (pixel) | 3 | 0,4 ± 0,2 | 39,8 ± 3,0 |
| LBP + SVM | 3 | 0,1 ± 0,1 | 37,9 ± 3,4 |
| LBP + RF | 3 | 0,0 ± 0,0 | 35,0 ± 3,9 |
| HOG + SVM | 3 | 1,2 ± 0,6 | 39,5 ± 2,4 |
| Gabor + SVM | 3 | 0,7 ± 0,2 | 51,9 ± 8,0 |
| ResNet18 | 3 | 0,0 ± 0,0 | 38,8 ± 2,4 |
| EfficientNet-B0 | 3 | 0,1 ± 0,3 | 30,8 ± 1,4 |
| MobileNetV3-Small | 3 | 0,1 ± 0,1 | 47,3 ± 4,8 |

Fora da diagonal = média dos 20 pares (ataque de treino != ataque de teste).

## Tabela 7 - E4, severidade: APCER (todos os ataques) por intensidade do ataque no teste

| método | sutil (x0,25) | leve (x0,5) | medio (x1) | forte (x1,5) |
|---|---|---|---|---|
| Baseline (pixel) | 50,2 ± 3,4 | 25,8 ± 1,8 | 2,2 ± 1,0 | 3,1 ± 0,2 |
| LBP + SVM | 31,9 ± 2,6 | 11,4 ± 1,9 | 0,1 ± 0,1 | 0,0 ± 0,0 |
| LBP + RF | 37,9 ± 4,5 | 15,8 ± 2,7 | 0,2 ± 0,2 | 0,1 ± 0,1 |
| HOG + SVM | 67,0 ± 1,3 | 34,6 ± 0,6 | 1,4 ± 0,6 | 0,2 ± 0,2 |
| Gabor + SVM | 70,8 ± 4,8 | 41,1 ± 5,0 | 3,0 ± 1,6 | 0,7 ± 0,6 |
| ResNet18 | 39,0 ± 3,0 | 8,8 ± 4,9 | 0,1 ± 0,1 | 0,0 ± 0,0 |
| EfficientNet-B0 | 36,5 ± 2,8 | 15,8 ± 2,4 | 0,1 ± 0,1 | 0,0 ± 0,0 |
| MobileNetV3-Small | 33,0 ± 6,7 | 10,9 ± 5,7 | 0,1 ± 0,3 | 0,0 ± 0,0 |

Modelo e limiar do cenário A; x1 = intensidade usada no treino.
