import os
from datetime import datetime

from train_subsamples import train_subsample

# Subsamples and optimizers for Phase 1 sweep
SUBSAMPLES = ['subsampling_01', 'subsampling_05', 'subsampling_08']
OPTIMIZERS = ['adam', 'adamw', 'sgd']
LEARNING_RATE = 1e-3  # Use best LR from Phase 1
NUM_EPOCHS = 30

ROOT = os.path.abspath(os.path.dirname(__file__))
RESULT_MD = os.path.join(ROOT, 'optimizer_sweep_results.md')

results = []

start_time = datetime.utcnow().isoformat() + 'Z'
print(f"Starting optimizer sweep at {start_time}")
print(f"Optimizers to test: {OPTIMIZERS}")
print(f"Learning rate: {LEARNING_RATE}")
print(f"Epochs per run: {NUM_EPOCHS}")
print()

for subs in SUBSAMPLES:
    for opt in OPTIMIZERS:
        run_name = f'{opt}_lr{LEARNING_RATE:.0e}_ep{NUM_EPOCHS}'
        print(f"\n--- Running {subs} with {opt} (run: {run_name}) ---")
        try:
            best_acc = train_subsample(subs, force=True, num_epochs=NUM_EPOCHS, run_name=run_name, 
                                     learning_rate=LEARNING_RATE, optimizer_name=opt)
        except Exception as e:
            print(f"Error running {subs} {opt}: {e}")
            best_acc = None
        results.append((subs, opt, best_acc))

# Write results to markdown file
with open(RESULT_MD, 'w') as f:
    f.write('# Optimizer Sweep Results\n\n')
    f.write(f'Start time (UTC): {start_time}\n')
    f.write(f'Epochs per run: {NUM_EPOCHS}\n')
    f.write(f'Learning rate: {LEARNING_RATE}\n')
    f.write(f'Optimizers tested: {OPTIMIZERS}\n\n')
    f.write('| Subsample | Optimizer | Best Val Acc |\n')
    f.write('|---|---|---:|\n')
    for subs, opt, acc in results:
        acc_str = f'{acc:.4f}' if acc is not None else 'ERROR'
        f.write(f'| {subs} | {opt} | {acc_str} |\n')

print(f"\nSweep finished. Results written to {RESULT_MD}")
