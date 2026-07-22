# Phase 2 Weight Decay Sweep Summary

## Experiment Details
- **Variable tested**: Weight decay (L2 regularization)
- **Values tested**: 0.0, 1e-05, 1e-04, 1e-03, 1e-02
- **Learning rate**: 1e-3 (best from Phase 1)
- **Optimizer**: Adam (best from Phase 1)
- **Head type**: MLP (best from Phase 1)
- **Trainable depth**: 3 (best from Phase 1)
- **Epochs**: 30
- **Subsamples**: 01, 05, 08

## Validation Accuracy Results

| Subsample | WD=0.0 | WD=1e-05 | WD=1e-04 | WD=1e-03 | WD=1e-02 | Best WD |
|-----------|--------|----------|----------|----------|----------|---------|
| subsampling_01 | 0.9281 | 0.9249 | 0.9249 | 0.9169 | 0.8834 | 0.0 |
| subsampling_05 | 0.9233 | 0.9345 | 0.9249 | 0.9233 | 0.8930 | 1e-05 |
| subsampling_08 | 0.9281 | 0.9233 | 0.9313 | 0.9185 | 0.8914 | 1e-04 |

## Key Findings

1. **Light weight decay helps**: WD=1e-05 to 1e-04 provides slight improvements or comparable performance to no weight decay for some subsamples.

2. **No weight decay works well**: WD=0.0 achieves 0.9233-0.9281, indicating the model doesn't strongly require L2 regularization with the current configuration.

3. **High weight decay hurts**: WD=1e-03 shows degradation (0.9169-0.9233), and WD=1e-02 shows significant degradation (0.8834-0.8934).

4. **Subsample-dependent optimal**: Different subsamples prefer different weight decay values:
   - subsampling_01: WD=0.0 best
   - subsampling_05: WD=1e-05 best (+1.12% over WD=0.0)
   - subsampling_08: WD=1e-04 best (+0.32% over WD=0.0)

5. **Best configuration**: WD=1e-05 provides the best overall performance (0.9233-0.9345) with minimal regularization overhead.

## Comparison to Phase 1 Best (WD=0.0)

**Phase 1 depth=3 (WD=0.0):**
- subsampling_01: 0.9329
- subsampling_05: 0.9217
- subsampling_08: 0.9217

**Phase 2 weight decay sweep:**
- subsampling_01: 0.9281 (WD=0.0) -0.48%
- subsampling_05: 0.9345 (WD=1e-05) +1.28%
- subsampling_08: 0.9313 (WD=1e-04) +0.96%

Light weight decay provides marginal improvement for 2/3 subsamples.

## Recommendation

**Use WD=1e-05** as the default weight decay. It provides the best overall performance with minimal regularization penalty.

## Next Steps

1. Dropout sweep - test different dropout rates in MLP head
2. Learning rate scheduling experiments
3. Combined hyperparameter search
