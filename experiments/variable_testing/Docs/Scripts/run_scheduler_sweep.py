import os
from datetime import datetime

from train_subsamples import train_subsample

# Phase 2: Learning rate scheduling experiments
SUBSAMPLES = ['subsampling_01', 'subsampling_05', 'subsampling_08']
SCHEDULERS = ['constant', 'cosine', 'step', 'plateau']
LEARNING_RATE = 1e-3  # Best from Phase 1
OPTIMIZER = 'adam'  # Best from Phase 1
HEAD_TYPE = 'mlp'  # Best from Phase 1
TRAINABLE_DEPTH = 3  # Best from Phase 1
WEIGHT_DECAY = 1e-05  # Best from Phase 2 weight decay sweep
DROPOUT_RATE = 0.2  # Best from Phase 2 dropout sweep
NUM_EPOCHS = 30

ROOT = os.path.abspath(os.path.dirname(__file__))
RESULT_MD = os.path.join(ROOT, 'scheduler_sweep_results.md')

results = []

start_time = datetime.utcnow().isoformat() + 'Z'
print(f"Starting scheduler sweep at {start_time}")
print(f"Schedulers to test: {SCHEDULERS}")
print(f"Learning rate: {LEARNING_RATE}")
print(f"Optimizer: {OPTIMIZER}")
print(f"Head type: {HEAD_TYPE}")
print(f"Trainable depth: {TRAINABLE_DEPTH}")
print(f"Weight decay: {WEIGHT_DECAY}")
print(f"Dropout rate: {DROPOUT_RATE}")
print(f"Epochs per run: {NUM_EPOCHS}")
print()

for subs in SUBSAMPLES:
    for sched in SCHEDULERS:
        run_name = f'{HEAD_TYPE}_depth{TRAINABLE_DEPTH}_wd{WEIGHT_DECAY:.0e}_drop{DROPOUT_RATE}_{sched}_lr{LEARNING_RATE:.0e}_ep{NUM_EPOCHS}'
        print(f"\n--- Running {subs} with scheduler={sched} (run: {run_name}) ---")
        try:
            best_acc = train_subsample(subs, force=True, num_epochs=NUM_EPOCHS, run_name=run_name, 
                                     learning_rate=LEARNING_RATE, optimizer_name=OPTIMIZER, 
                                     head_type=HEAD_TYPE, trainable_depth=TRAINABLE_DEPTH, 
                                     weight_decay=WEIGHT_DECAY, dropout_rate=DROPOUT_RATE,
                                     scheduler_type=sched)
        except Exception as e:
            print(f"Error running {subs} scheduler={sched}: {e}")
            best_acc = None
        results.append((subs, sched, best_acc))

# Write results to markdown file
with open(RESULT_MD, 'w') as f:
    f.write('# Learning Rate Scheduler Sweep Results (Phase 2)\n\n')
    f.write(f'Start time (UTC): {start_time}\n')
    f.write(f'Epochs per run: {NUM_EPOCHS}\n')
    f.write(f'Learning rate: {LEARNING_RATE}\n')
    f.write(f'Optimizer: {OPTIMIZER}\n')
    f.write(f'Head type: {HEAD_TYPE}\n')
    f.write(f'Trainable depth: {TRAINABLE_DEPTH}\n')
    f.write(f'Weight decay: {WEIGHT_DECAY}\n')
    f.write(f'Dropout rate: {DROPOUT_RATE}\n')
    f.write(f'Schedulers tested: {SCHEDULERS}\n')
    f.write('Scheduler details:\n')
    f.write('- constant: No scheduling\n')
    f.write('- cosine: Cosine annealing over full training\n')
    f.write('- step: Step decay by 0.1 every 10 epochs\n')
    f.write('- plateau: Reduce LR by 0.1 when val acc plateaus for 5 epochs\n\n')
    f.write('| Subsample | Scheduler | Best Val Acc |\n')
    f.write('|---|---|---:|\n')
    for subs, sched, acc in results:
        acc_str = f'{acc:.4f}' if acc is not None else 'ERROR'
        f.write(f'| {subs} | {sched} | {acc_str} |\n')

print(f"\nSweep finished. Results written to {RESULT_MD}")
