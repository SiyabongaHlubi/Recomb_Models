# Classifier Head Sweep Results

Start time (UTC): 2026-06-27T13:21:32.768894Z
Epochs per run: 30
Learning rate: 0.001
Optimizer: adam
Head types tested: ['linear', 'mlp', 'mlp_dropout']

| Subsample | Head Type | Best Val Acc |
|---|---|---:|
| subsampling_01 | linear | 0.8706 |
| subsampling_01 | mlp | 0.9137 |
| subsampling_01 | mlp_dropout | 0.9073 |
| subsampling_05 | linear | 0.8690 |
| subsampling_05 | mlp | 0.9042 |
| subsampling_05 | mlp_dropout | 0.8914 |
| subsampling_08 | linear | 0.8754 |
| subsampling_08 | mlp | 0.8978 |
| subsampling_08 | mlp_dropout | 0.8930 |
