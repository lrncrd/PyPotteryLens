# Controlli contro gli errori di YOLO

Test: CALES, CRUST, PDG (indipendenti da YOLO). Sviluppo: QF (nel training di YOLO; serve solo a scegliere la soglia dell'asse). Morano e Monte Bibele esclusi: gold troppo rumoroso (diag_yolo.md). Abbinamento su IoU delle maschere >= 0,5 con i "Pot" del gold; IC 95 % bootstrap sulle pagine, appaiato con YOLO.

Soglia dell'asse scelta su QF: **0.9** (F1 su QF per soglia: 0.2: 94.2, 0.3: 94.4, 0.4: 94.3, 0.5: 94.3, 0.6: 94.6, 0.7: 94.6, 0.8: 94.6, 0.9: 94.6).

## test (103 pagine, 487 vasi)

| metodo | P % | R % | F1 % | ΔF1 vs YOLO [IC 95] | TP | FP | FN |
|---|---|---|---|---|---|---|---|
| thr_0.25+sam | 98.9 | 94.7 | 96.7 | +1.2 [+0.2, +2.4] | 461 | 5 | 26 |
| rescue_axis+sam | 99.1 | 94.0 | 96.5 | +1.0 [+0.1, +2.0] | 458 | 4 | 29 |
| rescue_and+sam | 99.1 | 94.0 | 96.5 | +1.0 [+0.1, +2.0] | 458 | 4 | 29 |
| filter+rescue_and+sam | 99.1 | 93.8 | 96.4 | +0.9 [+0.0, +2.0] | 457 | 4 | 30 |
| thr_0.1+sam | 97.7 | 94.9 | 96.2 | +0.7 [-0.3, +1.8] | 462 | 11 | 25 |
| rescue_gemma+sam | 97.9 | 94.7 | 96.2 | +0.7 [-0.3, +1.9] | 461 | 10 | 26 |
| rescue_or+sam | 97.9 | 94.7 | 96.2 | +0.7 [-0.3, +2.0] | 461 | 10 | 26 |
| yolo+sam | 99.1 | 93.4 | 96.2 | +0.6 [+0.0, +1.8] | 455 | 4 | 32 |
| thr_0.25 | 98.3 | 94.0 | 96.1 | +0.6 [+0.0, +1.1] | 458 | 8 | 29 |
| filter_gemma+sam | 99.1 | 93.2 | 96.1 | +0.5 [-0.2, +1.6] | 454 | 4 | 33 |
| rescue_axis | 98.5 | 93.4 | 95.9 | +0.3 [+0.0, +0.7] | 455 | 7 | 32 |
| rescue_and | 98.5 | 93.4 | 95.9 | +0.3 [+0.0, +0.7] | 455 | 7 | 32 |
| filter+rescue_and | 98.5 | 93.2 | 95.8 | +0.2 [-0.2, +0.6] | 454 | 7 | 33 |
| thr_0.1 | 97.0 | 94.3 | 95.6 | +0.1 [-0.6, +0.7] | 459 | 14 | 28 |
| rescue_gemma | 97.2 | 94.0 | 95.6 | +0.1 [-0.6, +0.7] | 458 | 13 | 29 |
| rescue_or | 97.2 | 94.0 | 95.6 | +0.1 [-0.6, +0.7] | 458 | 13 | 29 |
| yolo | 98.5 | 92.8 | 95.6 | — | 452 | 7 | 35 |
| filter_gemma | 98.5 | 92.6 | 95.4 | -0.1 [-0.4, +0.0] | 451 | 7 | 36 |

## dev (62 pagine, 205 vasi)

| metodo | P % | R % | F1 % | ΔF1 vs YOLO [IC 95] | TP | FP | FN |
|---|---|---|---|---|---|---|---|
| rescue_axis+sam | 96.0 | 94.1 | 95.1 | +0.8 [+0.0, +2.0] | 193 | 8 | 12 |
| rescue_and+sam | 96.0 | 94.1 | 95.1 | +0.8 [+0.0, +2.0] | 193 | 8 | 12 |
| filter+rescue_and+sam | 96.0 | 94.1 | 95.1 | +0.8 [+0.0, +2.0] | 193 | 8 | 12 |
| yolo+sam | 96.0 | 93.7 | 94.8 | +0.5 [+0.0, +1.6] | 192 | 8 | 13 |
| filter_gemma+sam | 96.0 | 93.7 | 94.8 | +0.5 [+0.0, +1.6] | 192 | 8 | 13 |
| rescue_axis | 95.5 | 93.7 | 94.6 | +0.3 [+0.0, +0.9] | 192 | 9 | 13 |
| rescue_and | 95.5 | 93.7 | 94.6 | +0.3 [+0.0, +0.9] | 192 | 9 | 13 |
| filter+rescue_and | 95.5 | 93.7 | 94.6 | +0.3 [+0.0, +0.9] | 192 | 9 | 13 |
| yolo | 95.5 | 93.2 | 94.3 | — | 191 | 9 | 14 |
| filter_gemma | 95.5 | 93.2 | 94.3 | +0.0 [+0.0, +0.0] | 191 | 9 | 14 |
| thr_0.25+sam | 93.3 | 95.1 | 94.2 | -0.1 [-2.2, +1.6] | 195 | 14 | 10 |
| rescue_gemma+sam | 92.0 | 95.6 | 93.8 | -0.5 [-3.5, +1.6] | 196 | 17 | 9 |
| rescue_or+sam | 92.0 | 95.6 | 93.8 | -0.5 [-3.3, +1.5] | 196 | 17 | 9 |
| thr_0.25 | 92.8 | 94.6 | 93.7 | -0.6 [-2.6, +0.9] | 194 | 15 | 11 |
| rescue_gemma | 91.5 | 95.1 | 93.3 | -1.0 [-3.6, +0.8] | 195 | 18 | 10 |
| rescue_or | 91.5 | 95.1 | 93.3 | -1.0 [-3.7, +0.8] | 195 | 18 | 10 |
| thr_0.1+sam | 90.3 | 95.6 | 92.9 | -1.4 [-4.6, +0.8] | 196 | 21 | 9 |
| thr_0.1 | 89.9 | 95.1 | 92.4 | -1.9 [-5.2, +0.1] | 195 | 22 | 10 |

## Gemma sul ritaglio: quanto sbaglia

"vaso" = il rilevamento corrisponde a un Pot del gold.

| split | fascia | vasi detti "sì" | vasi detti "no" | non-vasi detti "sì" | non-vasi detti "no" | senza risposta |
|---|---|---|---|---|---|---|
| test | accepted | 451 | 1 | 7 | 0 | 0 |
| test | low | 6 | 1 | 6 | 0 | 0 |
| dev | accepted | 191 | 0 | 9 | 0 | 0 |
| dev | low | 4 | 0 | 9 | 1 | 0 |

Tempo: 2.7 s per ritaglio (mediana).

## Quali pagine far rivedere

Errori di YOLO (soglia 0,5) secondo il gold. Una bandierina è utile se le pagine segnalate sono poche e contengono la maggior parte degli errori.

| split | bandierina | pagine segnalate | pagine con errori segnalate | vasi mancati su pagine segnalate | FP su pagine segnalate |
|---|---|---|---|---|---|
| test | low (deterministica) | 11/103 | 7/28 | 11/35 | 0/7 |
| test | gemma: missing | 20/103 | 10/28 | 15/35 | 0/7 |
| test | gemma: not_pottery | 0/103 | 0/28 | 0/35 | 0/7 |
| test | gemma: merged | 0/103 | 0/28 | 0/35 | 0/7 |
| test | gemma: qualsiasi | 20/103 | 10/28 | 15/35 | 0/7 |
| test | low o gemma | 25/103 | 11/28 | 16/35 | 0/7 |

| dev | low (deterministica) | 11/62 | 3/12 | 5/14 | 1/9 |
| dev | gemma: missing | 6/62 | 5/12 | 5/14 | 3/9 |
| dev | gemma: not_pottery | 2/62 | 2/12 | 0/14 | 2/9 |
| dev | gemma: merged | 0/62 | 0/12 | 0/14 | 0/9 |
| dev | gemma: qualsiasi | 6/62 | 5/12 | 5/14 | 3/9 |
| dev | low o gemma | 14/62 | 5/12 | 5/14 | 3/9 |

Controllo di pagina: 121 pagine, 24 s per pagina (mediana), 0 risposte non valide.

