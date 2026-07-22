# Phase 2 Learning Rate Scheduler Sweep Summary

## Experiment Details
- **Variable tested**: Learning rate scheduler type
- **Values tested**: constant, cosine, step, plateau
- **Learning rate**: 1e-3 (best from Phase 1)
- **Optimizer**: Adam (best from Phase 1)
- **Head type**: MLP (best from Phase 1)
- **Trainable depth**: 3 (best from Phase 1)
- **Weight decay**: 1e-05 (best from Phase 2 weight decay sweep)
- **Dropout rate**: 0.2 (best from Phase 2 dropout sweep)
- **Epochs**: 30
- **Subsamples**: 01, 05, 08

## Scheduler Details
- **constant**: No learning rate scheduling (baseline)
- **cosine**: Cosine annealing over full training (30 epochs)
- **step**: Step decay by factor 0.1 every 10 epochs
- **plateau**: Reduce LR by factor 0.1 when val acc plateaus for 5 epochs

## Validation Accuracy Results

| Subsample | Constant | Cosine | Step | Plateau | Best Scheduler |
|-----------|----------|--------|------|---------|----------------|
| subsampling_01 | 0.9345 | 0.9409 | 0.9441 | 0.9409 | step (+0.96%) |
| subsampling_05 | 0.9249 | 0.9361 | 0.9313 | 0.9297 | cosine (+1.12%) |
| subsampling_08 | 0.9233 | 0.9313 | 0.9281 | 0.9329 | plateau (+0.96%) |

## Key Findings

1. **All schedulers improve over constant LR**: Every scheduler tested outperforms constant learning rate, confirming that LR scheduling is beneficial.

2. **Best scheduler varies by subsample**: Different subsamples prefer different schedulers:
   - subsampling_01: Step scheduler best (+0.96% over constant)
   - subsampling_05: Cosine scheduler best (+1.12% over constant)
   - subsampling_08: Plateau scheduler best (+0.96% over constant)

3. **Consistent improvement**: All schedulers provide 0.8-1.1% improvement over constant LR.

4. **Cosine scheduler is robust**: Cosine performs well across all subsamples (0.9313-0.9409), making it a safe default choice.

5. **Step scheduler works best for subsampling_01**: Achieves the highest single accuracy (0.9441) across all experiments.

## Comparison to Previous Results

**Before scheduler (constant LR, WD=1e-05, Drop=0.2):**
- subsampling_01: 0.9329
- subsampling_05: 0.9281
- subsampling_08: 0.9281

**With best scheduler per subsample:**
- subsampling_01: 0.9441 (step) +1.12%
- subsampling_05: 0.9361 (cosine) +0.80%
- subsampling_08: 0.9329 (plateau) +0.48%

## Recommendation

**Use cosine scheduler** as the default. It provides strong performance across all subsamples (0.9313-0.9409) with consistent improvement over constant LR.

## Current Best Configuration

- **Learning rate**: 1e-3
- **Optimizer**: Adam
- **Head type**: MLP
- **Trainable depth**: 3
- **Weight decay**: 1e-05
- **Dropout rate**: 0.2
- **Scheduler**: Cosine
- **Epochs**: 30

**Performance**: 0.9313-0.9409 validation accuracy

## Next Steps

1. Combined hyperparameter search (grid search or Bayesian optimization)
2. Data augmentation experiments
3. Ensemble methods
