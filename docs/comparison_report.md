# Cross-Evaluation Comparison Report

## Model Configuration Summary

- **Baseline VGG-16**: Pretrained VGG-16, frozen feature extractor, binary head
- **Baseline ResNet-50**: ResNet-50, lr=1e-4, Adam, linear head, frozen backbone, 30 epochs
- **Optimized ResNet-50**: ResNet-50, lr=1e-3, Adam, MLP head, depth=3, wd=1e-5, dropout=0.2, cosine scheduler

## Cross-Evaluation Metrics

| Metric | VGG-16 | ResNet-BL | ResNet-OPT |
|---|---:|---:|---:|
| Mean in-fold test accuracy (diagonal) | 0.9174 | 0.7794 | 0.9267 |
| Mean cross-test accuracy (off-diagonal) | 0.9184 | 0.7768 | 0.9255 |
| Overall cross-test mean | 0.9183 | 0.7770 | 0.9256 |
| Cross-test standard deviation | 0.0113 | 0.0149 | 0.0100 |
| Best transfer performance | 0.9409 | 0.8163 | 0.9473 |
| Worst transfer performance | 0.8962 | 0.7364 | 0.9026 |

## Per-Subsample In-Fold Test Accuracy (Diagonal)

| Subsample | VGG-16 | ResNet-BL | ResNet-OPT |
|---|---:|---:|---:|
| subsampling_01 | 0.9105 | 0.7540 | 0.9361 |
| subsampling_02 | 0.9153 | 0.7700 | 0.9137 |
| subsampling_03 | 0.9249 | 0.7764 | 0.9217 |
| subsampling_04 | 0.9169 | 0.7812 | 0.9329 |
| subsampling_05 | 0.8850 | 0.7748 | 0.9105 |
| subsampling_06 | 0.8962 | 0.7604 | 0.9105 |
| subsampling_07 | 0.9281 | 0.8003 | 0.9473 |
| subsampling_08 | 0.9377 | 0.7843 | 0.9377 |
| subsampling_09 | 0.9377 | 0.7923 | 0.9297 |
| subsampling_10 | 0.9217 | 0.8003 | 0.9265 |

## Per-Subsample Cross-Test Mean Accuracy

| Subsample | VGG-16 | ResNet-BL | ResNet-OPT |
|---|---:|---:|---:|
| subsampling_01 | 0.9231 | 0.7706 | 0.9303 |
| subsampling_02 | 0.9239 | 0.7665 | 0.9263 |
| subsampling_03 | 0.9190 | 0.7765 | 0.9228 |
| subsampling_04 | 0.9217 | 0.7813 | 0.9313 |
| subsampling_05 | 0.9059 | 0.7820 | 0.9167 |
| subsampling_06 | 0.9059 | 0.7761 | 0.9233 |
| subsampling_07 | 0.9209 | 0.7861 | 0.9308 |
| subsampling_08 | 0.9207 | 0.7797 | 0.9275 |
| subsampling_09 | 0.9185 | 0.7654 | 0.9169 |
| subsampling_10 | 0.9230 | 0.7863 | 0.9303 |

## Interpretation

The optimized ResNet-50 shows the best cross-test mean accuracy, indicating
superior generalization across different subsamples compared to both baselines.

Key findings:
- VGG-16: Mean cross-test accuracy = 0.9183 ± 0.0113
- ResNet-50 Baseline: Mean cross-test accuracy = 0.7770 ± 0.0149
- ResNet-50 Optimized: Mean cross-test accuracy = 0.9256 ± 0.0100
