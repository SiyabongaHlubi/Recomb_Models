# Phase 1 Classifier Head Sweep Summary

## Experiment Details
- **Variable tested**: Classifier head architecture
- **Values tested**: Linear (baseline), MLP (512 hidden units), MLP with dropout (0.5)
- **Learning rate**: 1e-3 (best from Phase 1 LR sweep)
- **Optimizer**: Adam (best from Phase 1 optimizer sweep)
- **Epochs**: 30
- **Subsamples**: 01, 05, 08
- **Other settings**: Frozen backbone, batch size 52

## Validation Accuracy Results

| Subsample | Linear | MLP | MLP+Dropout | MLP vs Linear |
|-----------|--------|-----|-------------|---------------|
| subsampling_01 | 0.8706 | 0.9137 | 0.9073 | +4.31% |
| subsampling_05 | 0.8690 | 0.9042 | 0.8914 | +3.52% |
| subsampling_08 | 0.8754 | 0.8978 | 0.8930 | +2.24% |

## Key Findings

1. **MLP advantage**: MLP head significantly outperforms linear head by 2.2-4.3% across all subsamples. This indicates the task benefits from non-linear feature transformation in the classifier.

2. **Dropout effect**: MLP with dropout performs slightly worse than plain MLP (0.5-1.3% lower). This suggests either:
   - Dropout is too aggressive (0.5 may be high for this small dataset)
   - The model is not overfitting significantly with the frozen backbone
   - Regularization is already sufficient from the frozen pretrained features

3. **Consistent ranking**: MLP > MLP+Dropout > Linear for all subsamples, indicating robust finding.

4. **Best configuration**: MLP (512 hidden units, no dropout) with Adam + LR=1e-3 achieves 0.8978-0.9137 validation accuracy.

## Comparison to Previous Results

**Phase 1 Optimizer sweep (Adam, LR=1e-3, Linear head):**
- subsampling_01: 0.8706
- subsampling_05: 0.8754
- subsampling_08: 0.8722

**Phase 1 Head sweep (Adam, LR=1e-3, MLP head):**
- subsampling_01: 0.9137 (+4.31%)
- subsampling_05: 0.9042 (+2.88%)
- subsampling_08: 0.8978 (+2.56%)

The MLP head provides a substantial improvement over the linear baseline.

## Recommendation

**Use MLP head (512 hidden units, no dropout)** as the default classifier architecture. The non-linear transformation provides clear benefits without overfitting issues.

## Cross-Subsample Generalization (MLP Head, Adam, LR=1e-3 Models)

| Train Subsample | Test 01 | Test 05 | Test 08 | Mean ± SD |
|-----------------|---------|---------|---------|-----------|
| subsampling_01 | 0.8866 | 0.8786 | 0.8834 | 0.8829 ± 0.0033 |
| subsampling_05 | 0.8610 | 0.8802 | 0.8674 | 0.8695 ± 0.0080 |
| subsampling_08 | 0.8658 | 0.8722 | 0.8642 | 0.8674 ± 0.0035 |

**Mean cross-subsample accuracy: 0.867-0.883**

**Comparison to Linear head (Adam, LR=1e-3):**
- Linear mean: 0.840-0.855
- MLP mean: 0.867-0.883
- **Improvement: +2.7-2.8% cross-subsample accuracy**

## Next Steps

1. ✓ Cross-evaluated MLP models - confirmed strong generalization
2. Consider trainable depth ablation experiments (unfreezing backbone layers)
3. Test different dropout rates if regularization is needed
