import os
from datetime import datetime

from train_subsamples import train_subsample

# Phase 2: Regularization tuning - dropout sweep
SUBSAMPLES = ['subsampling_01', 'subsampling_05', 'subsampling_08']
DROPOUT_RATES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
LEARNING_RATE = 1e-3  # Best from Phase 1
OPTIMIZER = 'adam'  # Best from Phase 1
HEAD_TYPE = 'mlp'  # Best from Phase 1
TRAINABLE_DEPTH = 3  # Best from Phase 1
WEIGHT_DECAY = 1e-05  # Best from Phase 2 weight decay sweep
NUM_EPOCHS = 30

ROOT = os.path.abspath(os.path.dirname(__file__))
RESULT_MD = os.path.join(ROOT, 'dropout_sweep_results.md')

results = []

start_time = datetime.utcnow().isoformat() + 'Z'
print(f"Starting dropout sweep at {start_time}")
print(f"Dropout rates to test: {DROPOUT_RATES}")
print(f"Learning rate: {LEARNING_RATE}")
print(f"Optimizer: {OPTIMIZER}")
print(f"Head type: {HEAD_TYPE}")
print(f"Trainable depth: {TRAINABLE_DEPTH}")
print(f"Weight decay: {WEIGHT_DECAY}")
print(f"Epochs per run: {NUM_EPOCHS}")
print()

for subs in SUBSAMPLES:
    for dr in DROPOUT_RATES:
        dr_name = f'drop{dr:.1f}' if dr > 0 else 'drop0'
        run_name = f'{HEAD_TYPE}_depth{TRAINABLE_DEPTH}_wd{WEIGHT_DECAY:.0e}_{dr_name}_lr{LEARNING_RATE:.0e}_ep{NUM_EPOCHS}'
        print(f"\n--- Running {subs} with dropout_rate={dr} (run: {run_name}) ---")
        try:
            best_acc = train_subsample(subs, force=True, num_epochs=NUM_EPOCHS, run_name=run_name, 
                                     learning_rate=LEARNING_RATE, optimizer_name=OPTIMIZER, 
                                     head_type=HEAD_TYPE, trainable_depth=TRAINABLE_DEPTH, 
                                     weight_decay=WEIGHT_DECAY, dropout_rate=dr)
        except Exception as e:
            print(f"Error running {subs} dropout_rate={dr}: {e}")
            best_acc = None
        results.append((subs, dr, best_acc))

# Write results to markdown file
with open(RESULT_MD, 'w') as f:
    f.write('# Dropout Sweep Results (Phase 2)\n\n')
    f.write(f'Start time (UTC): {start_time}\n')
    f.write(f'Epochs per run: {NUM_EPOCHS}\n')
    f.write(f'Learning rate: {LEARNING_RATE}\n')
    f.write(f'Optimizer: {OPTIMIZER}\n')
    f.write(f'Head type: {HEAD_TYPE}\n')
    f.write(f'Trainable depth: {TRAINABLE_DEPTH}\n')
    f.write(f'Weight decay: {WEIGHT_DECAY}\n')
    f.write(f'Dropout rates tested: {DROPOUT_RATES}\n\n')
    f.write('| Subsample | Dropout Rate | Best Val Acc |\n')
    f.write('|---|---|---:|\n')
    for subs, dr, acc in results:
        acc_str = f'{acc:.4f}' if acc is not None else 'ERROR'
        f.write(f'| {subs} | {dr:.1f} | {acc_str} |\n')

print(f"\nSweep finished. Results written to {RESULT_MD}")
