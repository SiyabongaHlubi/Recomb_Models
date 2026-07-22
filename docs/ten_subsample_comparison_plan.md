# Plan to Compare Optimized ResNet-50, Baseline ResNet-50, and Baseline VGG-16 Across All 10 Subsamples

## Objective

Use all 10 subsample groups as independent repeated experiments to test whether the optimized ResNet-50 configuration generalizes better than:

- the baseline ResNet-50 configuration already implemented in the repository, and
- the baseline VGG-16 configuration described in the VGG-16 training guide.

The main comparison metric should be cross-subsample generalization, because the project goal is not only strong performance on one split, but stable performance across different random data draws.

---

## 1. Experimental setup

### Models to compare

1. Baseline VGG-16
   - Pretrained VGG-16 backbone
   - Binary classifier head
   - Frozen feature extractor except the final classifier
   - Same preprocessing and train/validation/test splits as the other models
   - Use the configuration described in the VGG-16 guide as the reference baseline

2. Baseline ResNet-50
   - Pretrained ResNet-50 backbone
   - Binary classifier head
   - Frozen backbone
   - Learning rate: 1e-4
   - Optimizer: Adam
   - Head: linear fully connected layer
   - Epochs: 30
   - This is the baseline configuration implied by the current ResNet-50 training script

3. Optimized ResNet-50
   - Pretrained ResNet-50 backbone
   - Adam optimizer
   - Learning rate: 1e-3
   - Head: MLP with 512 hidden units
   - Trainable depth: unfreeze layers 1, 2, and 3 (depth = 3)
   - Weight decay: 1e-5
   - Dropout: 0.2
   - Scheduler: cosine annealing
   - Epochs: 30
   - This is the strongest configuration suggested by the optimization report

---

## 2. How to use all 10 subsample groups

Treat each subsample folder as one independent trial:

- subsampling_01
- subsampling_02
- subsampling_03
- subsampling_04
- subsampling_05
- subsampling_06
- subsampling_07
- subsampling_08
- subsampling_09
- subsampling_10

For each subsample, repeat the following steps for all three model types:

1. Train on the TRAIN split of that subsample
2. Tune or select the best model using the VALIDATION split of that same subsample
3. Evaluate on the TEST split of that same subsample
4. Save the trained model checkpoint and its metrics

This produces 10 in-fold test results for each architecture, one for each subsample.

---

## 3. Recommended training protocol

### A. Common settings across all models

Use the same data protocol for fair comparison:

- Same image preprocessing pipeline
- Same train/validation/test splits per subsample
- Same class labels and binary task definition
- Same random seed policy for all runs
- Same evaluation metric: accuracy

### B. Model-specific settings

- VGG-16 baseline: follow the VGG-16 guide and existing evaluation workflow
- Baseline ResNet-50: use the current ResNet-50 training defaults
- Optimized ResNet-50: use the optimized hyperparameters from the ResNet-50 report

If compute budget allows, repeat each experiment with 3 different seeds and report mean and standard deviation. If not, start with one seed and then expand to 3 seeds for the best candidates.

---

## 4. Cross-evaluation plan

Cross-evaluation is the most important part of the study because it tests whether a model trained on one subsample can generalize to the other 9 subsamples.

### Cross-evaluation procedure

For each trained model:

1. Take the model trained on subsampling_i
2. Evaluate it on the TEST set of subsampling_j for every j = 1 to 10
3. Record the accuracy in a 10 x 10 matrix

The matrix structure should be:

- Rows = model trained on a given subsample
- Columns = test dataset from another subsample

Example structure:

| Train model | Test on 01 | Test on 02 | ... | Test on 10 |
|---|---:|---:|---:|---:|
| subsampling_01 | ... | ... | ... | ... |
| subsampling_02 | ... | ... | ... | ... |
| subsampling_03 | ... | ... | ... | ... |

### Metrics to compute from the matrix

For each model family, compute:

- Diagonal accuracy: accuracy when training and testing on the same subsample
- Mean off-diagonal accuracy: average accuracy across the 9 non-diagonal test sets
- Cross-test mean: mean of all 10 test evaluations for each trained model
- Cross-test standard deviation: stability across different test sets
- Best and worst transfer performance
- Mean TP, TN, FP, and FN across folds
- Mean sensitivity, specificity, precision, FPR, and FNR

This is the most direct way to compare the three model families under identical conditions.

---

## 5. Recommended analysis workflow

### Step 1: Train the baseline models

Train all three architectures on all 10 subsamples using the same split structure.

### Step 2: Generate in-fold results

For each subsample and each model, record:

- validation accuracy
- test accuracy
- best checkpoint epoch
- training time
- true positives (TP)
- true negatives (TN)
- false positives (FP)
- false negatives (FN)
- sensitivity / recall
- specificity
- precision
- false positive rate
- false negative rate

### Step 3: Generate cross-evaluation matrices

For each model family, produce one 10 x 10 accuracy matrix.

### Step 4: Compare models

Use the following ranking order:

1. Cross-test mean accuracy
2. In-fold test accuracy
3. Cross-test standard deviation
4. Stability across subsamples

The optimized ResNet-50 should be considered better only if it improves cross-test mean accuracy and remains stable across most folds.

---

## 6. Suggested output files

For each model family, save:

- one per-fold metrics CSV
- one cross-evaluation matrix CSV
- one summary markdown report
- one comparison table for the final report

A useful naming scheme is:

- vgg16_subsample_results.csv
- resnet50_baseline_subsample_results.csv
- resnet50_optimized_subsample_results.csv
- vgg16_cross_eval.csv
- resnet50_baseline_cross_eval.csv
- resnet50_optimized_cross_eval.csv

---

## 7. Interpretation rules

A result should be considered meaningful only if:

- the optimized ResNet-50 improves the mean cross-test accuracy over the baseline ResNet-50, and
- the improvement is visible across most subsamples rather than only one favorable fold, and
- the standard deviation does not become much worse.

---

## 8. Comparison table

| Model | Configuration | Mean in-fold test accuracy | Mean cross-test accuracy | Cross-test SD | Mean TP / TN / FP / FN | Mean sensitivity / specificity | Interpretation |
|---|---|---:|---:|---:|---|---|---|
| Baseline VGG-16 | Pretrained VGG-16, frozen feature extractor, binary head | TBD | TBD | TBD | TBD | TBD | Reference benchmark |
| Baseline ResNet-50 | ResNet-50, lr=1e-4, Adam, linear head, frozen backbone, 30 epochs | TBD | TBD | TBD | TBD | TBD | Current default baseline |
| Optimized ResNet-50 | ResNet-50, lr=1e-3, Adam, MLP head, depth=3, wd=1e-5, dropout=0.2, cosine scheduler | TBD | TBD | TBD | TBD | TBD | Candidate best configuration |

---

## 9. Practical recommendation

The most defensible evaluation is:

1. Train each model on all 10 subsamples
2. Evaluate each trained model on the full 10-fold test suite
3. Compare the three architectures using the same cross-evaluation matrix
4. Report both the mean performance and the spread across subsamples

That design will show whether the optimized ResNet-50 is truly better than both baselines in a robust and scientifically fair way.
