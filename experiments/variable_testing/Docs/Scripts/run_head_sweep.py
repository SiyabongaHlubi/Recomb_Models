import os
from datetime import datetime

from train_subsamples import train_subsample

# Subsamples and head types for Phase 1 sweep
SUBSAMPLES = ['subsampling_01', 'subsampling_05', 'subsampling_08']
HEAD_TYPES = ['linear', 'mlp', 'mlp_dropout']
LEARNING_RATE = 1e-3  # Best from Phase 1
OPTIMIZER = 'adam'  # Best from Phase 1
NUM_EPOCHS = 30

ROOT = os.path.abspath(os.path.dirname(__file__))
RESULT_MD = os.path.join(ROOT, 'head_sweep_results.md')

results = []

start_time = datetime.utcnow().isoformat() + 'Z'
print(f"Starting classifier head sweep at {start_time}")
print(f"Head types to test: {HEAD_TYPES}")
print(f"Learning rate: {LEARNING_RATE}")
print(f"Optimizer: {OPTIMIZER}")
print(f"Epochs per run: {NUM_EPOCHS}")
print()

for subs in SUBSAMPLES:
    for head in HEAD_TYPES:
        run_name = f'{head}_lr{LEARNING_RATE:.0e}_ep{NUM_EPOCHS}'
        print(f"\n--- Running {subs} with {head} (run: {run_name}) ---")
        try:
            best_acc = train_subsample(subs, force=True, num_epochs=NUM_EPOCHS, run_name=run_name, 
                                     learning_rate=LEARNING_RATE, optimizer_name=OPTIMIZER, head_type=head)
        except Exception as e:
            print(f"Error running {subs} {head}: {e}")
            best_acc = None
        results.append((subs, head, best_acc))

# Write results to markdown file
with open(RESULT_MD, 'w') as f:
    f.write('# Classifier Head Sweep Results\n\n')
    f.write(f'Start time (UTC): {start_time}\n')
    f.write(f'Epochs per run: {NUM_EPOCHS}\n')
    f.write(f'Learning rate: {LEARNING_RATE}\n')
    f.write(f'Optimizer: {OPTIMIZER}\n')
    f.write(f'Head types tested: {HEAD_TYPES}\n\n')
    f.write('| Subsample | Head Type | Best Val Acc |\n')
    f.write('|---|---|---:|\n')
    for subs, head, acc in results:
        acc_str = f'{acc:.4f}' if acc is not None else 'ERROR'
        f.write(f'| {subs} | {head} | {acc_str} |\n')

print(f"\nSweep finished. Results written to {RESULT_MD}")
