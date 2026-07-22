import os
from datetime import datetime

from train_subsamples import train_subsample

# Subsamples and epoch choices for the sweep (baseline per optimization plan)
SUBSAMPLES = ['subsampling_01', 'subsampling_05', 'subsampling_08']
EPOCHS = [10, 20, 30]

ROOT = os.path.abspath(os.path.dirname(__file__))
RESULT_MD = os.path.join(ROOT, 'epoch_sweep_results.md')

results = []

start_time = datetime.utcnow().isoformat() + 'Z'
print(f"Starting epoch sweep at {start_time}")
for subs in SUBSAMPLES:
    for n in EPOCHS:
        run_name = f'epochs_{n}'
        print(f"\n--- Running {subs} with {n} epochs (run: {run_name}) ---")
        try:
            best_acc = train_subsample(subs, force=True, num_epochs=n, run_name=run_name)
        except Exception as e:
            print(f"Error running {subs} {n} epochs: {e}")
            best_acc = None
        results.append((subs, n, best_acc))

# Write results to markdown file
with open(RESULT_MD, 'w') as f:
    f.write('# Epoch Sweep Results\n\n')
    f.write(f'Start time (UTC): {start_time}\n\n')
    f.write('| Subsample | Epochs | Best Val Acc |\n')
    f.write('|---|---:|---:|\n')
    for subs, n, acc in results:
        acc_str = f'{acc:.4f}' if acc is not None else 'ERROR'
        f.write(f'| {subs} | {n} | {acc_str} |\n')

print(f"\nSweep finished. Results written to {RESULT_MD}")
