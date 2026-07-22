# Phase 1 Learning Rate Sweep Summary

## Experiment Details
- **Variable tested**: Learning rate
- **Values tested**: 3e-05, 1e-04, 3e-04, 1e-03
- **Epochs**: 30 (based on Phase 0 results)
- **Subsamples**: 01, 05, 08
- **Other settings**: Frozen backbone, Adam optimizer, batch size 52

## Validation Accuracy Results

| Subsample | LR=3e-05 | LR=1e-04 | LR=3e-04 | LR=1e-03 | Best Improvement |
|-----------|----------|----------|----------|----------|------------------|
| subsampling_01 | 0.7604 | 0.7812 | 0.8211 | 0.8626 | +8.14% (vs 1e-04) |
| subsampling_05 | 0.7780 | 0.7987 | 0.8403 | 0.8690 | +7.03% (vs 1e-04) |
| subsampling_08 | 0.7859 | 0.7987 | 0.8466 | 0.8738 | +7.51% (vs 1e-04) |

## Key Findings

1. **Learning rate impact**: Higher learning rates dramatically improve performance. LR=1e-3 achieves 0.86-0.87 validation accuracy, a ~8% improvement over the baseline LR=1e-4.

2. **Monotonic improvement**: Performance increases monotonically with learning rate across all subsamples, suggesting the baseline LR was too conservative.

3. **Consistent ranking**: LR=1e-3 > LR=3e-4 > LR=1e-4 > LR=3e-5 for all subsamples, indicating robust finding.

4. **Subsample consistency**: All subsamples show similar relative improvements, with subsampling_08 maintaining the highest absolute performance.

## Comparison to Phase 0 Baseline

The Phase 0 baseline used LR=1e-4 with 30 epochs, achieving:
- subsampling_01: 0.7875
- subsampling_05: 0.7955  
- subsampling_08: 0.8019

The LR sweep with LR=1e-3 achieves:
- subsampling_01: 0.8626 (+7.51%)
- subsampling_05: 0.8690 (+7.35%)
- subsampling_08: 0.8738 (+7.19%)

This confirms learning rate was a critical optimization variable.

## Cross-Subsample Generalization (LR=1e-3 Models)

| Train Subsample | Test 01 | Test 05 | Test 08 | Mean ± SD |
|-----------------|---------|---------|---------|-----------|
| subsampling_01 | 0.8450 | 0.8387 | 0.8387 | 0.8408 ± 0.0030 |
| subsampling_05 | 0.8307 | 0.8387 | 0.8259 | 0.8317 ± 0.0053 |
| subsampling_08 | 0.8387 | 0.8387 | 0.8371 | 0.8381 ± 0.0008 |

**Comparison to Phase 0 baseline (LR=1e-4):**
- Phase 0 mean: 0.765-0.768
- Phase 1 LR=1e-3 mean: 0.832-0.841
- **Improvement: +8.9-9.6% cross-subsample accuracy**

## Next Steps

1. ✓ Cross-evaluated LR=1e-3 models - confirmed strong generalization
2. Proceed with optimizer comparison using LR=1e-3 as the new baseline
3. Consider testing even higher LRs (e.g., 3e-3) if stability allows
