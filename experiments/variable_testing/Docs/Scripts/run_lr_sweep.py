import os
from datetime import datetime

from train_subsamples import train_subsample

# Subsamples and learning rates for Phase 1 sweep
SUBSAMPLES = ['subsampling_01', 'subsampling_05', 'subsampling_08']
LEARNING_RATES = [3e-5, 1e-4, 3e-4, 1e-3]
NUM_EPOCHS = 30  # Use 30 epochs based on Phase 0 results

ROOT = os.path.abspath(os.path.dirname(__file__))
RESULT_MD = os.path.join(ROOT, 'lr_sweep_results.md')

results = []

start_time = datetime.utcnow().isoformat() + 'Z'
print(f"Starting learning rate sweep at {start_time}")
print(f"Learning rates to test: {LEARNING_RATES}")
print(f"Epochs per run: {NUM_EPOCHS}")
print()

for subs in SUBSAMPLES:
    for lr in LEARNING_RATES:
        run_name = f'lr_{lr:.0e}_ep{NUM_EPOCHS}'
        print(f"\n--- Running {subs} with LR={lr:.0e} (run: {run_name}) ---")
        try:
            best_acc = train_subsample(subs, force=True, num_epochs=NUM_EPOCHS, run_name=run_name, learning_rate=lr)
        except Exception as e:
            print(f"Error running {subs} LR={lr:.0e}: {e}")
            best_acc = None
        results.append((subs, lr, best_acc))

# Write results to markdown file
with open(RESULT_MD, 'w') as f:
    f.write('# Learning Rate Sweep Results\n\n')
    f.write(f'Start time (UTC): {start_time}\n')
    f.write(f'Epochs per run: {NUM_EPOCHS}\n')
    f.write(f'Learning rates tested: {LEARNING_RATES}\n\n')
    f.write('| Subsample | Learning Rate | Best Val Acc |\n')
    f.write('|---|---:|---:|\n')
    for subs, lr, acc in results:
        lr_str = f'{lr:.0e}'
        acc_str = f'{acc:.4f}' if acc is not None else 'ERROR'
        f.write(f'| {subs} | {lr_str} | {acc_str} |\n')

print(f"\nSweep finished. Results written to {RESULT_MD}")
