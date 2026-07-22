# Phase 1 Optimizer Sweep Summary

## Experiment Details
- **Variable tested**: Optimizer type
- **Values tested**: Adam, AdamW, SGD (with momentum=0.9, weight_decay=0.0001)
- **Learning rate**: 1e-3 (best from Phase 1 LR sweep)
- **Epochs**: 30
- **Subsamples**: 01, 05, 08
- **Other settings**: Frozen backbone, batch size 52

## Validation Accuracy Results

| Subsample | Adam | AdamW | SGD | Best vs SGD |
|-----------|------|-------|-----|-------------|
| subsampling_01 | 0.8706 | 0.8706 | 0.7875 | +8.31% |
| subsampling_05 | 0.8754 | 0.8722 | 0.8051 | +7.03% |
| subsampling_08 | 0.8722 | 0.8706 | 0.8115 | +6.07% |

## Key Findings

1. **Adam vs AdamW**: Nearly identical performance (difference <0.3%). AdamW with weight decay performs similarly to Adam, suggesting the baseline regularization is sufficient.

2. **Adam vs SGD**: Adam significantly outperforms SGD by 6-8% across all subsamples. This is consistent with transfer learning scenarios where adaptive optimizers often excel.

3. **Consistent ranking**: Adam ≈ AdamW > SGD for all subsamples, indicating robust finding.

4. **Best configuration**: Adam with LR=1e-3 achieves 0.8706-0.8754 validation accuracy.

## Comparison to Previous Results

**Phase 1 LR sweep (Adam, LR=1e-3):**
- subsampling_01: 0.8626
- subsampling_05: 0.8690
- subsampling_08: 0.8738

**Phase 1 Optimizer sweep (Adam, LR=1e-3):**
- subsampling_01: 0.8706 (+0.80%)
- subsampling_05: 0.8754 (+0.64%)
- subsampling_08: 0.8722 (-0.16%)

Slight variations are within expected training stochasticity. Results are consistent.

## Recommendation

**Use Adam as the default optimizer** with LR=1e-3. AdamW offers no significant advantage for this task, and SGD underperforms.

## Cross-Subsample Generalization (Adam, LR=1e-3 Models)

| Train Subsample | Test 01 | Test 05 | Test 08 | Mean ± SD |
|-----------------|---------|---------|---------|-----------|
| subsampling_01 | 0.8498 | 0.8562 | 0.8578 | 0.8546 ± 0.0035 |
| subsampling_05 | 0.8355 | 0.8466 | 0.8387 | 0.8403 ± 0.0047 |
| subsampling_08 | 0.8498 | 0.8387 | 0.8355 | 0.8413 ± 0.0062 |

**Mean cross-subsample accuracy: 0.840-0.855**

## Next Steps

1. ✓ Cross-evaluated Adam models - confirmed strong generalization
2. Proceed with classifier head experiments using Adam + LR=1e-3
3. Consider trainable depth ablation experiments
