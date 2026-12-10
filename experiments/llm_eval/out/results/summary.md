# Estrazione dei vasi: YOLO, Gemma 4, SAM2 e combinazioni

Gold: ArchaeoVision `projects_eval`, 244 pagine revisionate, target = istanze di classe "Pot". Abbinamento greedy su IoU delle maschere >= 0,5. Intervalli al 95 % con bootstrap sulle pagine. QF è anche nei dati di training di YOLO, quindi è riportato a parte.

**Attenzione sulla forma delle maschere.** Il gold di ArchaeoVision sono le predizioni del suo SAM2 + LoRA, accettate o corrette a mano: 37 vasi su 942 sono marcati come corretti a mano. L'IoU delle maschere (mIoU) favorisce quindi per costruzione i metodi `+sam_lora`. Il confronto sul rilevamento (P, R, F1, e F1 sui riquadri) non ha questo problema.

## independent

| metodo | pagine | P % | R % | F1 % [IC 95] | ΔF1 vs YOLO [IC 95] | mIoU | F1 box % |
|---|---|---|---|---|---|---|---|
| yolo+sam_lora_pt | 182 | 96.0 | 86.8 | 91.2 [87.8, 93.9] | +1.0 [0.3, 2.1] | 0.96 | 90.9 |
| yolo+sam_lora | 182 | 95.8 | 86.7 | 91.0 [87.5, 93.7] | +0.9 [0.0, 1.9] | 0.96 | 90.9 |
| yolo | 182 | 94.9 | 85.9 | 90.2 [86.6, 93.0] | — | 0.91 | 91.2 |
| fuse_drop_gemma1120 | 182 | 96.7 | 83.3 | 89.5 [85.7, 92.5] | -0.7 [-1.7, 0.2] | 0.92 | 90.2 |
| yolo+sam_zs | 182 | 92.5 | 83.7 | 87.9 [84.2, 91.2] | -2.3 [-4.3, -0.4] | 0.93 | 91.0 |
| fuse_drop_gemma280 | 182 | 96.9 | 79.4 | 87.2 [82.8, 90.9] | -2.9 [-5.0, -1.3] | 0.92 | 88.1 |
| fuse_add_gemma1120 | 182 | 85.8 | 87.4 | 86.6 [82.7, 89.9] | -3.6 [-5.3, -2.1] | 0.91 | 87.5 |
| fuse_full_gemma1120+sam | 182 | 87.6 | 85.5 | 86.5 [82.8, 90.0] | -3.6 [-5.5, -1.7] | 0.91 | 86.5 |
| fuse_full_gemma1120 | 182 | 86.9 | 84.8 | 85.9 [81.5, 89.5] | -4.3 [-6.4, -2.5] | 0.91 | 86.5 |
| gemma1120_snap+sam_lora_pt | 182 | 86.0 | 84.0 | 85.0 [80.8, 88.6] | -5.2 [-7.6, -3.0] | 0.95 | 84.0 |
| gemma1120_snap+sam_lora | 182 | 85.7 | 83.7 | 84.7 [80.1, 88.4] | -5.5 [-7.8, -3.3] | 0.95 | 83.9 |
| gemma1120_snap+sam_zs | 182 | 83.3 | 81.4 | 82.4 [78.1, 86.3] | -7.8 [-10.7, -5.1] | 0.92 | 83.6 |
| gemma1120_snap | 182 | 81.7 | 79.8 | 80.7 [76.1, 84.9] | -9.5 [-12.4, -6.7] | 0.78 | 83.3 |
| fuse_add_gemma280 | 182 | 71.4 | 87.7 | 78.7 [74.0, 83.0] | -11.5 [-14.7, -8.5] | 0.91 | 79.8 |
| fuse_full_gemma280+sam | 182 | 72.1 | 82.4 | 76.9 [71.3, 81.6] | -13.3 [-17.5, -9.6] | 0.92 | 77.3 |
| fuse_full_gemma280 | 182 | 71.4 | 81.5 | 76.1 [71.1, 81.1] | -14.0 [-17.9, -10.6] | 0.92 | 77.1 |
| gemma280_snap+sam_lora | 182 | 70.4 | 80.7 | 75.2 [70.1, 80.0] | -14.9 [-18.8, -11.1] | 0.95 | 74.6 |
| gemma280_snap+sam_lora_pt | 182 | 70.4 | 80.7 | 75.2 [70.2, 80.1] | -14.9 [-19.0, -11.0] | 0.94 | 74.7 |
| gemma280_snap+sam_zs | 182 | 68.0 | 78.0 | 72.7 [67.3, 77.9] | -17.5 [-21.7, -13.5] | 0.92 | 74.5 |
| gemma280_snap | 182 | 66.5 | 76.3 | 71.0 [65.2, 76.1] | -19.1 [-23.3, -15.3] | 0.77 | 73.7 |
| gemma1120_box | 182 | 66.5 | 65.0 | 65.8 [61.2, 70.3] | -24.4 [-28.0, -20.7] | 0.65 | 82.2 |
| gemma280_box | 182 | 46.7 | 53.6 | 49.9 [45.1, 54.4] | -40.2 [-44.6, -36.2] | 0.62 | 69.9 |

Falsi positivi per tipo:

| metodo | FP | metallo | parti | altro | vaso mal segmentato | sfondo |
|---|---|---|---|---|---|---|
| yolo+sam_lora_pt | 27 | 2 | 0 | 11 | 7 | 7 |
| yolo+sam_lora | 28 | 2 | 0 | 11 | 7 | 8 |
| yolo | 34 | 2 | 0 | 11 | 17 | 4 |
| fuse_drop_gemma1120 | 21 | 2 | 0 | 10 | 6 | 3 |
| yolo+sam_zs | 50 | 2 | 0 | 11 | 29 | 8 |
| fuse_drop_gemma280 | 19 | 2 | 0 | 7 | 7 | 3 |
| fuse_add_gemma1120 | 107 | 18 | 4 | 27 | 31 | 27 |
| fuse_full_gemma1120+sam | 89 | 24 | 5 | 29 | 15 | 16 |
| fuse_full_gemma1120 | 94 | 18 | 4 | 26 | 20 | 26 |
| gemma1120_snap+sam_lora_pt | 101 | 25 | 6 | 28 | 24 | 18 |
| gemma1120_snap+sam_lora | 103 | 25 | 6 | 29 | 26 | 17 |
| gemma1120_snap+sam_zs | 120 | 24 | 6 | 29 | 44 | 17 |
| gemma1120_snap | 132 | 18 | 4 | 26 | 57 | 27 |
| fuse_add_gemma280 | 259 | 44 | 5 | 44 | 37 | 129 |
| fuse_full_gemma280+sam | 235 | 75 | 6 | 56 | 13 | 85 |
| fuse_full_gemma280 | 241 | 44 | 5 | 40 | 24 | 128 |
| gemma280_snap+sam_lora | 250 | 77 | 7 | 56 | 18 | 92 |
| gemma280_snap+sam_lora_pt | 250 | 71 | 7 | 52 | 19 | 101 |
| gemma280_snap+sam_zs | 270 | 75 | 7 | 55 | 41 | 92 |
| gemma280_snap | 283 | 44 | 5 | 40 | 63 | 131 |
| gemma1120_box | 241 | 15 | 2 | 22 | 166 | 36 |
| gemma280_box | 450 | 30 | 3 | 18 | 229 | 170 |

## QF (in YOLO training)

| metodo | pagine | P % | R % | F1 % [IC 95] | ΔF1 vs YOLO [IC 95] | mIoU | F1 box % |
|---|---|---|---|---|---|---|---|
| yolo+sam_lora | 62 | 96.0 | 93.7 | 94.8 [92.4, 97.1] | +0.5 [0.0, 1.7] | 0.95 | 94.3 |
| yolo+sam_lora_pt | 62 | 96.0 | 93.7 | 94.8 [92.4, 97.1] | +0.5 [0.0, 1.5] | 0.94 | 94.3 |
| yolo | 62 | 95.5 | 93.2 | 94.3 [91.8, 96.8] | — | 0.87 | 93.3 |
| fuse_drop_gemma1120 | 62 | 96.4 | 92.2 | 94.3 [91.8, 96.8] | -0.1 [-1.0, 1.1] | 0.87 | 93.3 |
| fuse_drop_gemma280 | 62 | 96.8 | 89.8 | 93.2 [89.9, 96.5] | -1.2 [-3.4, 0.6] | 0.87 | 92.2 |
| yolo+sam_zs | 62 | 91.5 | 89.3 | 90.4 [85.3, 94.6] | -4.0 [-7.7, -0.9] | 0.92 | 93.8 |
| gemma1120_snap+sam_lora | 62 | 83.3 | 95.1 | 88.8 [82.5, 93.0] | -5.5 [-12.1, -0.9] | 0.93 | 88.4 |
| gemma1120_snap+sam_lora_pt | 62 | 82.9 | 94.6 | 88.4 [82.6, 92.5] | -5.9 [-12.0, -1.1] | 0.93 | 88.4 |
| fuse_add_gemma1120 | 62 | 81.7 | 96.1 | 88.3 [82.1, 92.3] | -6.0 [-11.3, -2.0] | 0.87 | 87.4 |
| fuse_full_gemma1120 | 62 | 82.3 | 95.1 | 88.2 [82.3, 92.3] | -6.1 [-12.2, -2.2] | 0.87 | 87.3 |
| fuse_full_gemma1120+sam | 62 | 82.3 | 95.1 | 88.2 [82.0, 92.2] | -6.1 [-12.6, -2.2] | 0.87 | 86.9 |
| gemma1120_snap+sam_zs | 62 | 80.8 | 92.2 | 86.1 [79.1, 90.8] | -8.2 [-15.1, -2.9] | 0.90 | 87.5 |
| fuse_add_gemma280 | 62 | 64.5 | 96.6 | 77.3 [63.7, 86.5] | -17.0 [-30.2, -7.8] | 0.87 | 76.6 |
| gemma1120_snap | 62 | 71.8 | 82.0 | 76.5 [70.3, 82.5] | -17.8 [-25.3, -11.2] | 0.74 | 87.5 |
| fuse_full_gemma280 | 62 | 64.3 | 93.2 | 76.1 [63.0, 85.7] | -18.2 [-32.1, -9.1] | 0.87 | 75.3 |
| fuse_full_gemma280+sam | 62 | 64.0 | 92.7 | 75.7 [61.4, 85.1] | -18.6 [-31.6, -9.3] | 0.87 | 74.9 |
| gemma280_snap+sam_lora_pt | 62 | 64.1 | 90.7 | 75.2 [60.9, 84.6] | -19.2 [-33.4, -9.6] | 0.91 | 74.3 |
| gemma280_snap+sam_lora | 62 | 63.1 | 89.3 | 73.9 [60.7, 83.7] | -20.4 [-34.7, -10.6] | 0.92 | 73.5 |
| gemma280_snap+sam_zs | 62 | 61.0 | 86.3 | 71.5 [57.8, 81.6] | -22.8 [-36.8, -13.0] | 0.89 | 73.1 |
| gemma280_snap | 62 | 52.8 | 74.6 | 61.8 [49.7, 70.1] | -32.5 [-45.2, -23.0] | 0.72 | 71.9 |
| gemma1120_box | 62 | 45.7 | 52.2 | 48.7 [40.3, 56.5] | -45.6 [-54.6, -37.5] | 0.64 | 84.7 |
| gemma280_box | 62 | 30.0 | 42.4 | 35.2 [24.7, 43.8] | -59.2 [-70.1, -48.9] | 0.62 | 69.1 |

Falsi positivi per tipo:

| metodo | FP | metallo | parti | altro | vaso mal segmentato | sfondo |
|---|---|---|---|---|---|---|
| yolo+sam_lora | 8 | 2 | 1 | 0 | 4 | 1 |
| yolo+sam_lora_pt | 8 | 2 | 1 | 0 | 4 | 1 |
| yolo | 9 | 2 | 1 | 0 | 5 | 1 |
| fuse_drop_gemma1120 | 7 | 0 | 1 | 0 | 5 | 1 |
| fuse_drop_gemma280 | 6 | 0 | 0 | 0 | 5 | 1 |
| yolo+sam_zs | 17 | 2 | 1 | 0 | 13 | 1 |
| gemma1120_snap+sam_lora | 39 | 9 | 11 | 13 | 2 | 4 |
| gemma1120_snap+sam_lora_pt | 40 | 9 | 11 | 13 | 4 | 3 |
| fuse_add_gemma1120 | 44 | 11 | 11 | 7 | 6 | 9 |
| fuse_full_gemma1120 | 42 | 9 | 11 | 7 | 6 | 9 |
| fuse_full_gemma1120+sam | 42 | 9 | 13 | 13 | 5 | 2 |
| gemma1120_snap+sam_zs | 45 | 9 | 13 | 13 | 8 | 2 |
| fuse_add_gemma280 | 109 | 37 | 12 | 38 | 6 | 16 |
| gemma1120_snap | 66 | 9 | 11 | 7 | 30 | 9 |
| fuse_full_gemma280 | 106 | 35 | 11 | 38 | 6 | 16 |
| fuse_full_gemma280+sam | 107 | 36 | 11 | 41 | 7 | 12 |
| gemma280_snap+sam_lora_pt | 104 | 37 | 11 | 41 | 3 | 12 |
| gemma280_snap+sam_lora | 107 | 38 | 11 | 41 | 5 | 12 |
| gemma280_snap+sam_zs | 113 | 36 | 11 | 41 | 12 | 13 |
| gemma280_snap | 137 | 35 | 11 | 38 | 37 | 16 |
| gemma1120_box | 127 | 9 | 8 | 7 | 91 | 12 |
| gemma280_box | 203 | 29 | 9 | 32 | 103 | 30 |

## F1 % per pubblicazione

| metodo | CALES | CRUST | Monte_Bibele | Morano | PDG | QF |
|---|---|---|---|---|---|---|
| fuse_add_gemma1120 | 93.1 | 97.6 | 80.4 | 65.5 | 96.5 | 88.3 |
| fuse_add_gemma280 | 89.4 | 95.2 | 70.6 | 51.6 | 91.2 | 77.3 |
| fuse_drop_gemma1120 | 94.8 | 94.7 | 88.3 | 66.7 | 98.8 | 94.3 |
| fuse_drop_gemma280 | 94.5 | 97.4 | 86.2 | 51.7 | 98.8 | 93.2 |
| fuse_full_gemma1120 | 93.2 | 94.7 | 79.1 | 61.2 | 96.5 | 88.2 |
| fuse_full_gemma1120+sam | 93.7 | 94.7 | 79.1 | 63.6 | 96.5 | 88.2 |
| fuse_full_gemma280 | 89.2 | 100.0 | 69.1 | 35.4 | 91.2 | 76.1 |
| fuse_full_gemma280+sam | 89.7 | 100.0 | 69.1 | 37.4 | 92.3 | 75.7 |
| gemma1120_box | 68.3 | 63.2 | 60.9 | 48.5 | 87.2 | 48.7 |
| gemma1120_snap | 88.7 | 89.5 | 71.8 | 54.6 | 94.2 | 76.5 |
| gemma1120_snap+sam_lora | 93.1 | 94.7 | 75.5 | 58.5 | 96.5 | 88.8 |
| gemma1120_snap+sam_lora_pt | 93.1 | 94.7 | 75.5 | 60.0 | 96.5 | 88.4 |
| gemma1120_snap+sam_zs | 91.5 | 94.7 | 67.3 | 56.9 | 96.5 | 86.1 |
| gemma280_box | 56.4 | 40.0 | 42.6 | 22.0 | 81.3 | 35.2 |
| gemma280_snap | 84.8 | 90.0 | 64.3 | 27.8 | 89.0 | 61.8 |
| gemma280_snap+sam_lora | 88.8 | 95.0 | 66.7 | 34.3 | 92.3 | 73.9 |
| gemma280_snap+sam_lora_pt | 88.8 | 100.0 | 66.7 | 33.7 | 92.3 | 75.2 |
| gemma280_snap+sam_zs | 86.8 | 100.0 | 59.4 | 31.7 | 92.3 | 71.5 |
| yolo | 94.7 | 97.6 | 89.6 | 70.8 | 98.8 | 94.3 |
| yolo+sam_lora | 95.3 | 97.6 | 89.6 | 73.9 | 98.8 | 94.8 |
| yolo+sam_lora_pt | 95.5 | 97.6 | 90.5 | 73.2 | 98.8 | 94.8 |
| yolo+sam_zs | 93.9 | 97.6 | 80.6 | 67.7 | 98.8 | 90.4 |

**gemma1120**: 244 pagine, 22 s/pagina in media (totale 1.5 h), 1 pagine con risposta non valida. Dati letti in `results/gemma1120_fields.csv`.

**gemma280**: 244 pagine, 23 s/pagina in media (totale 1.5 h), 0 pagine con risposta non valida. Dati letti in `results/gemma280_fields.csv`.
