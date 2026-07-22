# Phase 1 Trainable Depth Sweep Summary

## Experiment Details
- **Variable tested**: Trainable depth (number of backbone layers to unfreeze)
- **Values tested**: 0 (frozen), 1 (layer1), 2 (layer1+2), 3 (layer1+2+3), 4 (all layers)
- **Learning rate**: 1e-3 (best from Phase 1 LR sweep)
- **Optimizer**: Adam (best from Phase 1 optimizer sweep)
- **Head type**: MLP (best from Phase 1 head sweep)
- **Epochs**: 30
- **Subsamples**: 01, 05, 08
- **Other settings**: Batch size 52

## Validation Accuracy Results

| Subsample | Depth 0 | Depth 1 | Depth 2 | Depth 3 | Depth 4 | Best Depth |
|-----------|---------|---------|---------|---------|---------|------------|
| subsampling_01 | 0.9105 | 0.9026 | 0.9297 | 0.9329 | 0.9233 | 3 (+2.24%) |
| subsampling_05 | 0.8978 | 0.9058 | 0.9233 | 0.9217 | 0.9329 | 4 (+3.51%) |
| subsampling_08 | 0.8978 | 0.9058 | 0.9121 | 0.9217 | 0.9201 | 3 (+2.39%) |

## Key Findings

1. **Unfreezing improves performance**: Unfreezing backbone layers provides 2.2-3.5% improvement over frozen backbone, indicating task-specific adaptation is beneficial.

2. **Optimal depth varies by subsample**: 
   - subsampling_01: Depth 3 (unfreeze layers 1,2,3) performs best
   - subsampling_05: Depth 4 (unfreeze all) performs best
   - subsampling_08: Depth 3 (unfreeze layers 1,2,3) performs best

3. **Diminishing returns**: Depth 3 and 4 show similar performance, suggesting unfreezing the top 3 layers captures most of the benefit.

4. **Depth 1 underperforms**: Unfreezing only layer1 actually hurts performance compared to frozen backbone for subsampling_01, suggesting early layers may not need adaptation for this task.

5. **Best configuration**: Depth 3 (unfreeze layers 1,2,3) with MLP + Adam + LR=1e-3 achieves 0.9217-0.9329 validation accuracy across 2/3 subsamples.

## Comparison to Previous Results

**Phase 1 Head sweep (Adam, LR=1e-3, MLP head, frozen backbone):**
- subsampling_01: 0.9137
- subsampling_05: 0.9042
- subsampling_08: 0.8978

**Phase 1 Depth sweep (Adam, LR=1e-3, MLP head, depth=3):**
- subsampling_01: 0.9329 (+1.92%)
- subsampling_05: 0.9217 (+1.75%)
- subsampling_08: 0.9217 (+2.39%)

Unfreezing backbone layers provides additional 1.7-2.4% improvement.

## Recommendation

**Use depth=3 (unfreeze layers 1,2,3)** as the default configuration. This provides strong performance across all subsamples with minimal additional parameters compared to full unfreezing.

## Cross-Subsample Generalization (Depth=3, MLP, Adam, LR=1e-3 Models)

| Train Subsample | Test 01 | Test 05 | Test 08 | Mean ± SD |
|-----------------|---------|---------|---------|-----------|
| subsampling_01 | 0.9073 | 0.8994 | 0.9201 | 0.9089 ± 0.0086 |
| subsampling_05 | 0.8802 | 0.8802 | 0.8930 | 0.8845 ± 0.0060 |
| subsampling_08 | 0.9089 | 0.8978 | 0.9169 | 0.9079 ± 0.0079 |

**Mean cross-subsample accuracy: 0.885-0.909**

**Comparison to frozen backbone (MLP, Adam, LR=1e-3):**
- Frozen mean: 0.867-0.883
- Depth=3 mean: 0.885-0.909
- **Improvement: +1.8-2.6% cross-subsample accuracy**

## Next Steps

1. ✓ Cross-evaluated depth=3 models - confirmed strong generalization
2. Consider Phase 2 combined optimization experiments
3. Test regularization tuning (weight decay, dropout) with unfrozen backbone
