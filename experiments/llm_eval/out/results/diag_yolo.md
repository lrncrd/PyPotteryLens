# Perché YOLO sbaglia: diagnosi sul gold

## independent: 104 vasi mancati su 737

| causa | n | % dei mancati |
|---|---|---|
| missed | 67 | 64 |
| merged | 17 | 16 |
| low_conf | 10 | 10 |
| bad_shape | 6 | 6 |
| gemma_only | 4 | 4 |

low_conf, confidenza: mediana 0.42, >=0.25: 7, >=0.1: 8

| pubblicazione | mancati | low_conf | merged | bad_shape | gemma_only | missed |
|---|---|---|---|---|---|---|
| CALES | 33 | 8 | 3 | 2 | 4 | 16 |
| Monte_Bibele | 16 | 0 | 4 | 0 | 0 | 12 |
| Morano | 53 | 2 | 10 | 4 | 0 | 37 |
| PDG | 2 | 0 | 0 | 0 | 0 | 2 |

Falsi positivi a 0.5: 34

| tipo | n | confidenza mediana |
|---|---|---|
| pot_bad | 11 | 0.86 |
| other | 11 | 0.96 |
| merged | 6 | 0.85 |
| background | 4 | 0.93 |
| metal | 2 | 0.64 |

| soglia | P | R | F1 |
|---|---|---|---|
| 0.05 | 91.7 | 87.2 | 89.4 |
| 0.1 | 92.8 | 87.0 | 89.8 |
| 0.15 | 93.7 | 87.0 | 90.2 |
| 0.2 | 94.3 | 87.0 | 90.5 |
| 0.25 | 94.3 | 86.8 | 90.4 |
| 0.3 | 94.4 | 86.8 | 90.5 |
| 0.35 | 94.7 | 86.8 | 90.6 |
| 0.4 | 94.9 | 86.7 | 90.6 |
| 0.45 | 94.9 | 86.3 | 90.4 |
| 0.5 | 94.9 | 85.9 | 90.2 |
| 0.6 | 95.3 | 85.8 | 90.3 |
| 0.7 | 95.7 | 84.7 | 89.8 |
| 0.8 | 95.9 | 82.9 | 88.9 |

## QF: 14 vasi mancati su 205

| causa | n | % dei mancati |
|---|---|---|
| low_conf | 5 | 36 |
| missed | 4 | 29 |
| merged | 3 | 21 |
| gemma_only | 1 | 7 |
| bad_shape | 1 | 7 |

low_conf, confidenza: mediana 0.38, >=0.25: 3, >=0.1: 4

| pubblicazione | mancati | low_conf | merged | bad_shape | gemma_only | missed |
|---|---|---|---|---|---|---|
| QF | 14 | 5 | 3 | 1 | 1 | 4 |

Falsi positivi a 0.5: 9

| tipo | n | confidenza mediana |
|---|---|---|
| pot_bad | 5 | 0.91 |
| metal | 2 | 0.59 |
| background | 1 | 0.96 |
| part | 1 | 0.77 |

| soglia | P | R | F1 |
|---|---|---|---|
| 0.05 | 85.6 | 95.6 | 90.3 |
| 0.1 | 89.9 | 95.1 | 92.4 |
| 0.15 | 92.4 | 94.6 | 93.5 |
| 0.2 | 92.8 | 94.6 | 93.7 |
| 0.25 | 92.8 | 94.6 | 93.7 |
| 0.3 | 93.3 | 94.6 | 93.9 |
| 0.35 | 93.7 | 94.6 | 94.2 |
| 0.4 | 94.1 | 93.7 | 93.9 |
| 0.45 | 94.1 | 93.2 | 93.6 |
| 0.5 | 95.5 | 93.2 | 94.3 |
| 0.6 | 95.9 | 92.2 | 94.0 |
| 0.7 | 96.4 | 90.7 | 93.5 |
| 0.8 | 96.8 | 88.3 | 92.3 |

## Soglia scelta lasciando fuori una pubblicazione

| pubblicazione esclusa | soglia scelta sulle altre | F1 a 0.5 | F1 alla soglia scelta |
|---|---|---|---|
| CALES | 0.7 | 94.7 | 93.6 |
| CRUST | 0.4 | 97.6 | 97.6 |
| Monte_Bibele | 0.4 | 89.6 | 89.6 |
| Morano | 0.4 | 70.8 | 70.8 |
| PDG | 0.4 | 98.8 | 98.8 |
