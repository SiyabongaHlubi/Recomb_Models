# Weight Decay Sweep Results (Phase 2)

Start time (UTC): 2026-06-28T21:04:37.987106Z
Epochs per run: 30
Learning rate: 0.001
Optimizer: adam
Head type: mlp
Trainable depth: 3
Weight decay values tested: [0.0, 1e-05, 0.0001, 0.001, 0.01]

| Subsample | Weight Decay | Best Val Acc |
|---|---|---:|
| subsampling_01 | 0e+00 | 0.9281 |
| subsampling_01 | 1e-05 | 0.9249 |
| subsampling_01 | 1e-04 | 0.9249 |
| subsampling_01 | 1e-03 | 0.9169 |
| subsampling_01 | 1e-02 | 0.8834 |
| subsampling_05 | 0e+00 | 0.9233 |
| subsampling_05 | 1e-05 | 0.9345 |
| subsampling_05 | 1e-04 | 0.9249 |
| subsampling_05 | 1e-03 | 0.9233 |
| subsampling_05 | 1e-02 | 0.8930 |
| subsampling_08 | 0e+00 | 0.9281 |
| subsampling_08 | 1e-05 | 0.9233 |
| subsampling_08 | 1e-04 | 0.9313 |
| subsampling_08 | 1e-03 | 0.9185 |
| subsampling_08 | 1e-02 | 0.8914 |
