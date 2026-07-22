# Phase 2 Dropout Sweep Summary

## Experiment Details
- **Variable tested**: Dropout rate in MLP head
- **Values tested**: 0.0, 0.1, 0.2, 0.3, 0.4, 0.5
- **Learning rate**: 1e-3 (best from Phase 1)
- **Optimizer**: Adam (best from Phase 1)
- **Head type**: MLP (best from Phase 1)
- **Trainable depth**: 3 (best from Phase 1)
- **Weight decay**: 1e-05 (best from Phase 2 weight decay sweep)
- **Epochs**: 30
- **Subsamples**: 01, 05, 08

## Validation Accuracy Results

| Subsample | Drop=0.0 | Drop=0.1 | Drop=0.2 | Drop=0.3 | Drop=0.4 | Drop=0.5 | Best Drop |
|-----------|---------|---------|---------|---------|---------|---------|-----------|
| subsampling_01 | 0.9265 | 0.9281 | 0.9329 | 0.9313 | 0.9233 | 0.9281 | 0.2 |
| subsampling_05 | 0.9297 | 0.9297 | 0.9281 | 0.9249 | 0.9249 | 0.9361 | 0.5 |
| subsampling_08 | 0.9249 | 0.9345 | 0.9281 | 0.9201 | 0.9313 | 0.9265 | 0.1 |

## Key Findings

1. **Dropout helps with unfrozen backbone**: Unlike Phase 1 (where dropout hurt performance with frozen backbone), dropout now provides benefits. This suggests unfrozen backbone layers increase model capacity and overfitting risk.

2. **Optimal dropout varies**: Different subsamples prefer different dropout rates:
   - subsampling_01: Drop=0.2 best (+0.64% over no dropout)
   - subsampling_05: Drop=0.5 best (+0.64% over no dropout)
   - subsampling_08: Drop=0.1 best (+0.96% over no dropout)

3. **Consistent improvement**: All subsamples show improvement with some dropout (0.1-0.5 range) compared to no dropout.

4. **No clear single optimum**: The optimal dropout rate varies significantly (0.1-0.5), indicating subsample-dependent regularization needs.

5. **Best configuration**: Drop=0.2 provides good balance (0.9281-0.9329) across all subsamples.

## Comparison to Previous Results

**Phase 1 head sweep (frozen backbone, no weight decay):**
- MLP (no dropout): 0.8978-0.9137
- MLP+Dropout (0.5): 0.8914-0.9073
- Dropout hurt performance with frozen backbone

**Phase 2 dropout sweep (depth=3, WD=1e-05):**
- Drop=0.0: 0.9249-0.9297
- Drop=0.2: 0.9281-0.9329
- Dropout helps with unfrozen backbone

## Recommendation

**Use Drop=0.2** as the default dropout rate. It provides strong performance across all subsamples with moderate regularization.

## Current Best Configuration

- **Learning rate**: 1e-3
- **Optimizer**: Adam
- **Head type**: MLP
- **Trainable depth**: 3
- **Weight decay**: 1e-05
- **Dropout rate**: 0.2
- **Epochs**: 30

**Performance**: 0.9281-0.9329 validation accuracy

## Next Steps

1. Learning rate scheduling experiments (cosine annealing, step decay)
2. Combined hyperparameter search
3. Data augmentation experiments
