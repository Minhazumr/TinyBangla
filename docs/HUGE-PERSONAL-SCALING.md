# Huge synthetic scaling — personal head

Fresh synthetic chunks, 1 pass each (compositional + templates new seeds + shipped-lexicon variants + agent paraphrases, spelling augment x2.25, Bangla upweight). Candidate only; shipped weights untouched. Synthetic only, no real-world claim. Stage/average selection used dev+noisy+unseen (disclosed, not blind).

| chunks | cum rows | dev | unseen_item | noisy L/M/H | brand | variant | synthetic |
|---:|---:|---:|---:|---|---:|---:|---:|
| shipped v5 | | 91.72 | 36.48 | 91.04/89.92/87.42 | 47.92 | 69.64 | 98.61 |
| 1 | 146,249 | 90.25 | 30.56 | 88.04/87.38/85.00 | 60.42 | 81.89 | 99.42 |
| 2 | 290,140 | 89.83 | 33.15 | 87.96/86.58/84.17 | 59.38 | 80.10 | 99.10 |
| 3 | 434,104 | 90.75 | 35.37 | 89.50/87.92/86.79 | 61.46 | 82.65 | 99.61 |
| 4 | 578,432 | 90.69 | 33.52 | 89.12/87.67/85.54 | 56.25 | 79.34 | 99.14 |
| 6 | 866,788 | 91.19 | 35.56 | 89.92/89.00/86.88 | 59.38 | 80.87 | 99.69 |
| 8 | 1,155,056 | 91.03 | 39.44 | 89.62/88.42/86.75 | 56.25 | 77.04 | 99.62 |
| 10 | 1,443,478 | 91.72 | 36.11 | 90.46/89.21/87.83 | 61.46 | 80.87 | 99.51 |
| 12 | 1,732,387 | 91.47 | 36.30 | 89.62/88.92/86.62 | 60.42 | 83.67 | 99.74 |
| 16 | 2,308,829 | 92.50 | 35.37 | 90.50/88.83/86.71 | 61.46 | 82.14 | 99.68 |
| 20 | 2,885,496 | 90.72 | 39.26 | 90.04/88.83/86.46 | 60.42 | 80.87 | 99.61 |

Plateau: dev 90.25% @146k, 91.19 @867k, 91.72 @1.44M, 91.47 @1.73M, 90.72 @2.89M — flat/oscillating after ~0.9M rows; robustness (variant/brand) gains persist. More same-distribution synthetic does not raise dev.

## Checkpoint averaging (SWA)

| swa_6_20 | | 92.11 | 37.41 | 90.79/89.38/87.46 | 59.38 | 82.91 | 99.67 |
| ship10_swa620 | | 92.50 | 37.78 | 91.29/89.71/87.71 | 59.38 | 83.16 | 99.69 |
| ship25_swa620 | | 92.44 | 38.89 | 91.75/90.17/88.12 | 58.33 | 81.89 | 99.62 |
| ship35_swa620 | | 93.67 | 35.74 | 91.92/90.46/88.54 | 55.21 | 81.89 | 99.61 |

Recommended candidate: `experiments/outputs/huge_personal_ship25_swa620_int8.npz` (0.25 shipped + 0.75 SWA of chunks 6/8/10/12/16/20, requantized, same dims/raw int8 size). Model acc vs shipped: dev 91.72->92.44, unseen_item 36.48->38.89, noisy 91.04/89.92/87.42->91.75/90.17/88.12, brand 47.92->58.33, variant 69.64->81.89, synthetic 98.61->99.62. Hybrid: dev 92.17->92.56, unseen 41.11->41.48, brand 62.50->63.54, variant 95.92->96.17; noisy-medium hybrid 90.58->90.50 (-0.08, only regression).
Caution: ship32-38 quantized dev jumps to ~93.7 while float dev ~92.6 and unseen drops — quantization/selection artifact risk, rejected in favour of balanced ship25. Gemini/critic + blind eval before ship; do not wire into Kotlin/assets yet.

Script: `experiments/train_huge_personal.py`. Data: `experiments/outputs/huge_personal_scaling.json`, `huge_personal_averages.json`.
