# Dropout Sweep Results (Phase 2)

Start time (UTC): 2026-06-29T08:07:16.550192Z
Epochs per run: 30
Learning rate: 0.001
Optimizer: adam
Head type: mlp
Trainable depth: 3
Weight decay: 1e-05
Dropout rates tested: [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

| Subsample | Dropout Rate | Best Val Acc |
|---|---|---:|
| subsampling_01 | 0.0 | 0.9265 |
| subsampling_01 | 0.1 | 0.9281 |
| subsampling_01 | 0.2 | 0.9329 |
| subsampling_01 | 0.3 | 0.9313 |
| subsampling_01 | 0.4 | 0.9233 |
| subsampling_01 | 0.5 | 0.9281 |
| subsampling_05 | 0.0 | 0.9297 |
| subsampling_05 | 0.1 | 0.9297 |
| subsampling_05 | 0.2 | 0.9281 |
| subsampling_05 | 0.3 | 0.9249 |
| subsampling_05 | 0.4 | 0.9249 |
| subsampling_05 | 0.5 | 0.9361 |
| subsampling_08 | 0.0 | 0.9249 |
| subsampling_08 | 0.1 | 0.9345 |
| subsampling_08 | 0.2 | 0.9281 |
| subsampling_08 | 0.3 | 0.9201 |
| subsampling_08 | 0.4 | 0.9313 |
| subsampling_08 | 0.5 | 0.9265 |
