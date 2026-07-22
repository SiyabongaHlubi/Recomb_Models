# Learning Rate Scheduler Sweep Results (Phase 2)

Start time (UTC): 2026-06-29T17:13:31.670582Z
Epochs per run: 30
Learning rate: 0.001
Optimizer: adam
Head type: mlp
Trainable depth: 3
Weight decay: 1e-05
Dropout rate: 0.2
Schedulers tested: ['constant', 'cosine', 'step', 'plateau']
Scheduler details:
- constant: No scheduling
- cosine: Cosine annealing over full training
- step: Step decay by 0.1 every 10 epochs
- plateau: Reduce LR by 0.1 when val acc plateaus for 5 epochs

| Subsample | Scheduler | Best Val Acc |
|---|---|---:|
| subsampling_01 | constant | 0.9345 |
| subsampling_01 | cosine | 0.9409 |
| subsampling_01 | step | 0.9441 |
| subsampling_01 | plateau | 0.9409 |
| subsampling_05 | constant | 0.9249 |
| subsampling_05 | cosine | 0.9361 |
| subsampling_05 | step | 0.9313 |
| subsampling_05 | plateau | 0.9297 |
| subsampling_08 | constant | 0.9233 |
| subsampling_08 | cosine | 0.9313 |
| subsampling_08 | step | 0.9281 |
| subsampling_08 | plateau | 0.9329 |
