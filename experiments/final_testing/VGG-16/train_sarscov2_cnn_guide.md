# Training the CNN for SARS-CoV-2 Recombinant Classification

This guide walks through a practical process for reproducing the convolutional neural network workflow described in the PLOS One study on classifying SARS-CoV-2 sequences as recombinant or non-recombinant.[cite:12] The paper used a two-phase transfer learning strategy built around a pre-trained VGG-16 model, first adapted on HIV-1 genomic spectrograms and then fine-tuned on SARS-CoV-2 genomic spectrograms.[cite:12]

## What the paper did

The study converted complete viral genomes into genomic spectrograms and used those images as inputs to a CNN classifier.[cite:12] The core architecture was VGG-16, with transfer learning applied in two stages: ImageNet to HIV-1, and then HIV-1 to SARS-CoV-2.[cite:12] The authors report that the best-performing SARS-CoV-2 configuration reached 94.60% test accuracy at 200 epochs.[cite:12]

## What you need first

Before training, obtain the experimental data package deposited on Zenodo under DOI `10.5281/zenodo.10848103`, which the paper lists as the study dataset resource.[cite:12] The paper also references a separate Zenodo record for genomic spectrograms of SARS-CoV-2 subsamplings, DOI `10.5281/zenodo.10848102`.[cite:19][cite:12] If only `10.5281/zenodo.10848103` is available, that should still be workable because it is the main experiment dataset referenced in the article.[cite:12]

Prepare a Python environment with libraries for deep learning and signal processing, such as PyTorch or TensorFlow, NumPy, SciPy, Pillow, and Matplotlib. The original implementation was done in MATLAB 2021b using Deep Learning Designer on an NVIDIA RTX 3090 system, but the method can be reproduced in a Python workflow because the model design and preprocessing steps are described at a conceptual level in the paper.[cite:12]

## Training workflow

### 1. Organize the datasets

Create separate directories for recombinant and non-recombinant classes.[cite:12] The paper worked with 1,565 recombinant SARS-CoV-2 sequences and balanced them by randomly selecting 1,565 non-recombinant sequences from a much larger pool.[cite:12] It then built 10 independent balanced subsamplings named `SUB_01` through `SUB_10` to test stability across random draws.[cite:12]

For each subsampling, split the data into training, validation, and test partitions using the same ratios as the paper: 60% training, 20% validation, and 20% test.[cite:12] Keeping the splits stratified by class is important so that recombinant and non-recombinant samples remain balanced in every partition.[cite:12]

### 2. Convert sequences into spectrograms

The model does not train directly on raw nucleotide strings; it trains on spectrogram images derived from the genomic signal.[cite:12] The paper used `scipy.signal.spectrogram` with `nperseg=256` to convert complete sequences into time-frequency representations.[cite:12] It analyzed frequencies in the range from 0 to 0.5 and visualized spectrogram intensity with a Jet-style color scale.[cite:12]

A practical approach is to convert the genome sequence into a numeric signal, generate a spectrogram with SciPy, and save each spectrogram as an image file for CNN input. If the Zenodo package already contains generated spectrograms, this preprocessing step can be skipped and training can start from the image dataset directly.[cite:12]

### 3. Build the first transfer-learning model

Start with an ImageNet-pretrained VGG-16 backbone, because the paper explicitly used a pre-trained VGG-16 architecture for transfer learning.[cite:12] In the original workflow, this model was first adapted to HIV-1 genomic spectrograms to learn a virus-recombination-sensitive representation before being reused for SARS-CoV-2 classification.[cite:12]

In practice, load VGG-16 from a standard deep learning library, replace the final classification layer with a binary output head, and fine-tune it on the HIV-1 spectrogram dataset. Save the resulting checkpoint as the intermediate HIV-1 transfer model, because that is the starting point for the SARS-CoV-2 training phase described in the study.[cite:12]

### 4. Fine-tune on SARS-CoV-2 spectrograms

Initialize the SARS-CoV-2 model with the weights from the HIV-1 transfer model rather than from plain ImageNet.[cite:12] Replace or verify the final classifier head for binary classification and train on the SARS-CoV-2 spectrogram training split.[cite:12]

The paper reports fixed hyperparameters of learning rate 0.0001 and batch size 52, and it compares epoch schedules of 10, 25, 50, 75, 100, 150, 200, and 250.[cite:12] Reproducing those same settings will keep the experiment as close as possible to the published setup.[cite:12]

### 5. Repeat across the full test bench

The study did not rely on a single training run.[cite:12] Instead, it trained 80 SARS-CoV-2 models in total, corresponding to 10 subsamplings multiplied by 8 different epoch settings.[cite:12] Running the full grid helps identify whether performance is robust across different random subsamples instead of being an artifact of one split.[cite:12]

Track every run with a simple experiment table containing subsampling ID, epoch count, validation accuracy, test accuracy, per-class accuracy, and AUC. This makes it much easier to compare results with the paper’s reported summary plots and tables.[cite:12]

### 6. Evaluate the trained models

The paper compares models using total test accuracy, per-category test accuracy, AUC, and the balance between the recombinant and non-recombinant classes.[cite:12] It also reports an inter-category standard deviation measure to identify models that perform evenly across both classes rather than favoring one class.[cite:12]

The best-performing configuration in the paper was the 200-epoch model, which achieved 94.60% test accuracy and strong balance between the two output categories.[cite:12] If a reproduction does not reach this result exactly, the most likely reasons are differences in preprocessing, spectrogram generation, random sampling, train-validation-test assignment, or implementation details between MATLAB and Python.[cite:12]

### 7. Add interpretability if desired

After training, the paper used Grad-CAM to visualize which parts of the spectrogram most influenced the CNN predictions.[cite:12] That analysis highlighted the Spike region as the main recombination hot zone and linked recombinant sequences to a strong signal around frequency 1/6.[cite:12]

This step is optional for reproducing the classifier itself, but it is useful if the goal is to reproduce the biological interpretation presented in the paper. In PyTorch, this can be implemented with a Grad-CAM package targeting the last convolutional layer of VGG-16.[cite:12]

## Suggested implementation order

1. Download and inspect the Zenodo dataset package.[cite:12]
2. Confirm whether it contains raw sequences, spectrogram images, labels, or pre-split subsets.[cite:12]
3. If needed, generate spectrograms using the paper’s preprocessing settings.[cite:12]
4. Train the HIV-1 transfer model from a pre-trained VGG-16 starting point.[cite:12]
5. Fine-tune that model on SARS-CoV-2 data using the published learning rate and batch size.[cite:12]
6. Repeat training across the 10 subsamplings and 8 epoch schedules.[cite:12]
7. Compare all runs and keep the best SARS-CoV-2 checkpoint.[cite:12]
8. Run Grad-CAM only after classification performance is stable.[cite:12]

## Practical notes for a Python version

A faithful Python reproduction does not require matching MATLAB exactly, but it does require preserving the experimental logic: spectrogram inputs, VGG-16, two-stage transfer learning, balanced classes, identical split structure, and the same hyperparameter grid.[cite:12] For that reason, the most important implementation choice is consistency in data preprocessing rather than the specific framework used.[cite:12]

When saving checkpoints, keep one best-model file per subsampling and epoch schedule, and log all metrics in a CSV file. That structure makes it easier to compare the final outputs to the paper’s reported performance and to audit which training decisions affected accuracy most strongly.[cite:12]

## Minimal checklist

| Item | Target |
|------|--------|
| CNN backbone | VGG-16 [cite:12] |
| Source pretraining | ImageNet, then HIV-1 transfer stage [cite:12] |
| SARS-CoV-2 classes | Recombinant vs non-recombinant [cite:12] |
| Balanced SARS-CoV-2 set | 1,565 + 1,565 per subsampling [cite:12] |
| Number of subsamplings | 10 [cite:12] |
| Data split | 60/20/20 train/validation/test [cite:12] |
| Batch size | 52 [cite:12] |
| Learning rate | 0.0001 [cite:12] |
| Epochs tested | 10, 25, 50, 75, 100, 150, 200, 250 [cite:12] |
| Best reported setting | 200 epochs, 94.60% test accuracy [cite:12] |

## Common pitfalls

The most common failure point is assuming the dataset alone is enough without matching the spectrogram-generation method closely.[cite:12] Another common problem is training directly from ImageNet on SARS-CoV-2 and skipping the HIV-1 intermediary stage, which would no longer match the published two-phase transfer design.[cite:12]

Class imbalance can also distort the results if the non-recombinant pool is not subsampled to match the recombinant count.[cite:12] Finally, reproducing only one train-test split may give a misleading estimate of performance, because the paper’s headline results come from repeated experiments across 10 independent balanced subsamplings.[cite:12]
