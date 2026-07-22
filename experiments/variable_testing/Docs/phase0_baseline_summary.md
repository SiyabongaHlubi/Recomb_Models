# Phase 0 Baseline Reconstruction Summary

## Experiment Details
- **Model**: ResNet-50 with pretrained backbone, frozen layers, trainable classifier only
- **Optimizer**: Adam, LR=1e-4
- **Batch size**: 52 (training), 32 (evaluation)
- **Preprocessing**: ImageNet-style (Resize 256, CenterCrop 224, Normalize)
- **Loss**: CrossEntropyLoss
- **Subsamples**: 01, 05, 08
- **Epoch configurations**: 10, 20, 30

## Validation Accuracy Results

| Subsample | 10 Epochs | 20 Epochs | 30 Epochs | Improvement (10→30) |
|-----------|-----------|-----------|-----------|---------------------|
| subsampling_01 | 0.7716 | 0.7764 | 0.7875 | +1.59% |
| subsampling_05 | 0.7780 | 0.7827 | 0.7955 | +1.75% |
| subsampling_08 | 0.7923 | 0.7987 | 0.8019 | +0.96% |

## Cross-Subsample Generalization (30 Epoch Models)

| Train Subsample | Test 01 | Test 05 | Test 08 | Mean ± SD |
|-----------------|---------|---------|---------|-----------|
| subsampling_01 | 0.7556 | 0.7636 | 0.7859 | 0.7684 ± 0.0128 |
| subsampling_05 | 0.7588 | 0.7668 | 0.7716 | 0.7657 ± 0.0053 |
| subsampling_08 | 0.7588 | 0.7684 | 0.7716 | 0.7662 ± 0.0054 |

## Key Findings

1. **Epoch impact**: Longer training consistently improves validation accuracy across all subsamples, confirming the optimization plan's hypothesis that the baseline is undertrained.

2. **Cross-subsample generalization**: Models trained on different subsamples show similar cross-subsample performance (0.765-0.768 mean), indicating reasonable generalization.

3. **Subsample variance**: subsampling_08 shows the highest validation accuracy but similar cross-subsample performance, suggesting it may be an easier fold.

4. **Baseline verification**: The reconstructed baseline matches the plan's fixed reference conditions and provides a solid foundation for Phase 1 experiments.

## Next Steps (Phase 1)

Per the optimization plan, proceed with single-variable experiments in order:
1. Learning rate sweep (0.00003, 0.0001, 0.0003, 0.001)
2. Optimizer comparison (Adam, AdamW, SGD with momentum)
3. Classifier head design variants
4. Trainable depth ablation (partial unfreezing)
5. Regularization tuning (weight decay, dropout)
6. Learning rate scheduling
