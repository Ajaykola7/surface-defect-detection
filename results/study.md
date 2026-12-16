| Detector | scratch | stain | bubble | pinhole | False rejects |
|---|---|---|---|---|---|
| Contrast rule | 4% | 4% | 26% | 40% | 1.0% |
| Learned from good parts only | 100% | 55% | 100% | 100% | 0.8% |
| CNN, 160 labelled defects of all four kinds | 67% | 80% | 89% | 96% | 1.0% |
| CNN, 160 labelled defects, **this kind left out** | 72% (56% to 82%) | 54% (48% to 61%) | 79% (64% to 95%) | 99% (98% to 100%) | 1.2% |

| AUROC | scratch | stain | bubble | pinhole |
|---|---|---|---|---|
| Contrast rule | 0.676 | 0.541 | 0.812 | 0.844 |
| Learned from good parts only | 1.000 | 0.902 | 1.000 | 1.000 |
| CNN, 160 labelled defects of all four kinds | 0.980 | 0.961 | 0.993 | 0.999 |

| Labelled defects for the CNN | scratch | stain | bubble | pinhole | False rejects |
|---|---|---|---|---|---|
| 8 | 34% | 30% | 41% | 32% | 1.3% |
| 20 | 45% | 45% | 56% | 46% | 0.8% |
| 40 | 46% | 62% | 69% | 58% | 0.8% |
| 160 | 67% | 80% | 89% | 96% | 1.0% |

| Hottest spot is on the defect | scratch | stain | bubble | pinhole |
|---|---|---|---|---|
| Contrast rule | 52% | 22% | 68% | 75% |
| Learned from good parts only | 100% | 78% | 100% | 100% |
| CNN, 160 labelled defects of all four kinds | 99% | 94% | 100% | 100% |
