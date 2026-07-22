import os
from datetime import datetime

from train_subsamples import train_subsample

# Phase 2: Regularization tuning - weight decay sweep
SUBSAMPLES = ['subsampling_01', 'subsampling_05', 'subsampling_08']
WEIGHT_DECAYS = [0.0, 1e-5, 1e-4, 1e-3, 1e-2]
LEARNING_RATE = 1e-3  # Best from Phase 1
OPTIMIZER = 'adam'  # Best from Phase 1
HEAD_TYPE = 'mlp'  # Best from Phase 1
TRAINABLE_DEPTH = 3  # Best from Phase 1
NUM_EPOCHS = 30

ROOT = os.path.abspath(os.path.dirname(__file__))
RESULT_MD = os.path.join(ROOT, 'weight_decay_sweep_results.md')

results = []

start_time = datetime.utcnow().isoformat() + 'Z'
print(f"Starting weight decay sweep at {start_time}")
print(f"Weight decay values to test: {WEIGHT_DECAYS}")
print(f"Learning rate: {LEARNING_RATE}")
print(f"Optimizer: {OPTIMIZER}")
print(f"Head type: {HEAD_TYPE}")
print(f"Trainable depth: {TRAINABLE_DEPTH}")
print(f"Epochs per run: {NUM_EPOCHS}")
print()

for subs in SUBSAMPLES:
    for wd in WEIGHT_DECAYS:
        wd_name = f'wd{wd:.0e}' if wd > 0 else 'wd0'
        run_name = f'{HEAD_TYPE}_depth{TRAINABLE_DEPTH}_{wd_name}_lr{LEARNING_RATE:.0e}_ep{NUM_EPOCHS}'
        print(f"\n--- Running {subs} with weight_decay={wd} (run: {run_name}) ---")
        try:
            best_acc = train_subsample(subs, force=True, num_epochs=NUM_EPOCHS, run_name=run_name, 
                                     learning_rate=LEARNING_RATE, optimizer_name=OPTIMIZER, 
                                     head_type=HEAD_TYPE, trainable_depth=TRAINABLE_DEPTH, 
                                     weight_decay=wd)
        except Exception as e:
            print(f"Error running {subs} weight_decay={wd}: {e}")
            best_acc = None
        results.append((subs, wd, best_acc))

# Write results to markdown file
with open(RESULT_MD, 'w') as f:
    f.write('# Weight Decay Sweep Results (Phase 2)\n\n')
    f.write(f'Start time (UTC): {start_time}\n')
    f.write(f'Epochs per run: {NUM_EPOCHS}\n')
    f.write(f'Learning rate: {LEARNING_RATE}\n')
    f.write(f'Optimizer: {OPTIMIZER}\n')
    f.write(f'Head type: {HEAD_TYPE}\n')
    f.write(f'Trainable depth: {TRAINABLE_DEPTH}\n')
    f.write(f'Weight decay values tested: {WEIGHT_DECAYS}\n\n')
    f.write('| Subsample | Weight Decay | Best Val Acc |\n')
    f.write('|---|---|---:|\n')
    for subs, wd, acc in results:
        acc_str = f'{acc:.4f}' if acc is not None else 'ERROR'
        f.write(f'| {subs} | {wd:.0e} | {acc_str} |\n')

print(f"\nSweep finished. Results written to {RESULT_MD}")
