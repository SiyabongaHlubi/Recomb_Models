# Trainable Depth Sweep Results

Start time (UTC): 2026-06-28T14:52:50.957608Z
Epochs per run: 30
Learning rate: 0.001
Optimizer: adam
Head type: mlp
Depth values tested: [0, 1, 2, 3, 4]
Depth legend: 0=frozen backbone, 1=unfreeze layer1, 2=unfreeze layer1+2, 3=unfreeze layer1+2+3, 4=unfreeze all

| Subsample | Depth | Best Val Acc |
|---|---|---:|
| subsampling_01 | 0 | 0.9105 |
| subsampling_01 | 1 | 0.9026 |
| subsampling_01 | 2 | 0.9297 |
| subsampling_01 | 3 | 0.9329 |
| subsampling_01 | 4 | 0.9233 |
| subsampling_05 | 0 | 0.8978 |
| subsampling_05 | 1 | 0.9058 |
| subsampling_05 | 2 | 0.9233 |
| subsampling_05 | 3 | 0.9217 |
| subsampling_05 | 4 | 0.9329 |
| subsampling_08 | 0 | 0.8978 |
| subsampling_08 | 1 | 0.9058 |
| subsampling_08 | 2 | 0.9121 |
| subsampling_08 | 3 | 0.9217 |
| subsampling_08 | 4 | 0.9201 |
