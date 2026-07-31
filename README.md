# SARS-CoV-2 Classification & CNN Architecture Optimization

This repository contains benchmarking, cross-evaluation, and scientific optimization pipelines for Deep Convolutional Neural Networks (CNNs) applied to SARS-CoV-2 binary classification tasks. It presents empirical evaluations comparing **VGG-16**, and **ResNet-50** architectures across multi-fold subsampling sets.

I would like to thank the authors of this paper: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0309391 as they did the major majority of the heavy lifting. I simply decided to investigate if it would be possible to make the same idea work with a lighter weight model.

---

## 📌 Key Findings & Benchmark Highlights

- **VGG-16 vs. ResNet-50 Benchmark**: VGG-16 significantly outperformed ResNet-50 across multi-dataset evaluation, achieving a **+14.5 percentage point advantage** in mean accuracy (VGG-16: `0.9345` vs. ResNet-50: `0.7855`).
- **ResNet-50 Scientific Optimization**: Systematic hyperparameter optimization improved ResNet-50 performance from baseline stability to high precision classification.
- **Cross-Fold Generalization**: Robust cross-evaluation demonstrated minimal variance across subsampling test folds, highlighting strong out-of-fold transferability.

For in-depth analytical reports, refer to the documentation in [`docs/`](./docs/).

---

## 📁 Repository Structure

```
.
├── README.md                           # Main project documentation
├── .gitignore                          # Excludes binaries, data, and cache files
├── requirements.txt                    # Python dependencies
├── docs/                               # Scientific reports & analysis documentation
│   ├── CNN_COMPARISON_ANALYSIS.md      # Detailed comparison between ResNet-50 & VGG-16
│   ├── comparison_report.md            # Benchmark comparison metrics summary
│   ├── interpretation_report.md        # Comprehensive diagnostic analysis
│   ├── llm_pairing_ideas.md            # Conceptual framework for LLM-CNN multimodal integration
│   ├── resnet50_optimization_final_report.md
│   ├── resnet50_scientific_optimization_plan.md
│   └── ten_subsample_comparison_plan.md
├── scripts/                            # Python scripts for metrics calculation & report generation
│   ├── calculate_advanced_metrics.py   # Statistical precision, recall, and F1 computation
│   └── generate_comparison_report.py   # Automated report generation utility
├── data/                               # Dataset directory structure
└── experiments/                        # Experiment checkpoints and evaluation outputs
    ├── final_testing/                  # Final evaluation runs & metrics
    └── variable_testing/               # Hyperparameter optimization runs
```

---

## 🛠️ Getting Started

### Prerequisites

Ensure you have Python 3.8+ installed. Install project dependencies via `pip`:

```bash
pip install -r requirements.txt
```

### Running Metric Calculations & Reports

To execute advanced metric calculations across cross-evaluation runs:

```bash
python scripts/calculate_advanced_metrics.py
```

To regenerate the automated comparison reports:

```bash
python scripts/generate_comparison_report.py
```

---

## 📖 Key Documentation

1. **[ResNet-50 vs VGG-16 Analysis](docs/CNN_COMPARISON_ANALYSIS.md)**: Deep dive into architectural transferability, standard deviations, and class performance.
2. **[ResNet-50 Optimization Report](docs/resnet50_optimization_final_report.md)**: Results from scientific tuning, learning rate schedules, and loss convergence.
3. **[Multimodal LLM Integration Ideas](docs/llm_pairing_ideas.md)**: Ideas for pairing vision outputs with Large Language Models for automated medical diagnostic reporting.

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.
