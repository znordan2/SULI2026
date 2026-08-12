import numpy as np
import json
from datetime import datetime

seed = 1000
shot_nums_path = '../../toksearch/shot_nums_v2.npy'
shot_nums = np.load(shot_nums_path)
unique_shots = np.unique(shot_nums)
rng = np.random.default_rng(seed)
rng.shuffle(unique_shots)


test_frac = 0.15
val_frac = 0.15
n_test = int(len(unique_shots) * test_frac)
n_val = int(len(unique_shots) * val_frac)
test_shots = unique_shots[:n_test]
val_shots = unique_shots[n_test : n_test + n_val]
train_shots = unique_shots[n_test + n_val:]

print(f"train: {len(train_shots)}  val: {len(val_shots)}  test: {len(test_shots)}")

save_path = '../../toksearch/shot_splits_v2'
np.savez(save_path, train_shots = train_shots, val_shots = val_shots, test_shots = test_shots)

metadata = {
    'seed': seed,
    'test_frac': test_frac,
    'val_frac': val_frac,
    'shot_nums_path': shot_nums_path,
    'n_unique_shots': int(len(unique_shots)),
    'n_train': int(len(train_shots)),
    'n_val': int(len(val_shots)),
    'n_test': int(len(test_shots)),
    'timestamp': datetime.now().isoformat(),
}
with open(save_path + '.json', 'w') as f:
    json.dump(metadata, f, indent=2)
