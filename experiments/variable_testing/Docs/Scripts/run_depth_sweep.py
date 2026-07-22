import os
from datetime import datetime

from train_subsamples import train_subsample

# Subsamples and trainable depths for Phase 1 sweep
SUBSAMPLES = ['subsampling_01', 'subsampling_05', 'subsampling_08']
DEPTH_VALUES = [0, 1, 2, 3, 4]  # 0=frozen, 1=layer1, 2=layer1+2, 3=layer1+2+3, 4=all
LEARNING_RATE = 1e-3  # Best from Phase 1
OPTIMIZER = 'adam'  # Best from Phase 1
HEAD_TYPE = 'mlp'  # Best from Phase 1
NUM_EPOCHS = 30

ROOT = os.path.abspath(os.path.dirname(__file__))
RESULT_MD = os.path.join(ROOT, 'depth_sweep_results.md')

results = []

start_time = datetime.utcnow().isoformat() + 'Z'
print(f"Starting trainable depth sweep at {start_time}")
print(f"Depth values to test: {DEPTH_VALUES}")
print(f"Learning rate: {LEARNING_RATE}")
print(f"Optimizer: {OPTIMIZER}")
print(f"Head type: {HEAD_TYPE}")
print(f"Epochs per run: {NUM_EPOCHS}")
print()

for subs in SUBSAMPLES:
    for depth in DEPTH_VALUES:
        depth_name = f'depth{depth}'
        run_name = f'{HEAD_TYPE}_{depth_name}_lr{LEARNING_RATE:.0e}_ep{NUM_EPOCHS}'
        print(f"\n--- Running {subs} with depth={depth} (run: {run_name}) ---")
        try:
            best_acc = train_subsample(subs, force=True, num_epochs=NUM_EPOCHS, run_name=run_name, 
                                     learning_rate=LEARNING_RATE, optimizer_name=OPTIMIZER, 
                                     head_type=HEAD_TYPE, trainable_depth=depth)
        except Exception as e:
            print(f"Error running {subs} depth={depth}: {e}")
            best_acc = None
        results.append((subs, depth, best_acc))

# Write results to markdown file
with open(RESULT_MD, 'w') as f:
    f.write('# Trainable Depth Sweep Results\n\n')
    f.write(f'Start time (UTC): {start_time}\n')
    f.write(f'Epochs per run: {NUM_EPOCHS}\n')
    f.write(f'Learning rate: {LEARNING_RATE}\n')
    f.write(f'Optimizer: {OPTIMIZER}\n')
    f.write(f'Head type: {HEAD_TYPE}\n')
    f.write(f'Depth values tested: {DEPTH_VALUES}\n')
    f.write('Depth legend: 0=frozen backbone, 1=unfreeze layer1, 2=unfreeze layer1+2, 3=unfreeze layer1+2+3, 4=unfreeze all\n\n')
    f.write('| Subsample | Depth | Best Val Acc |\n')
    f.write('|---|---|---:|\n')
    for subs, depth, acc in results:
        acc_str = f'{acc:.4f}' if acc is not None else 'ERROR'
        f.write(f'| {subs} | {depth} | {acc_str} |\n')

print(f"\nSweep finished. Results written to {RESULT_MD}")
