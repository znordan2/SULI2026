from runnerNN import sweep_hyperparams
import os
import json
from datetime import datetime
import numpy as np

if __name__ == '__main__':
    prepared_data_dir = os.path.join('prepared_data', 'run_20260723_145839')
    real_run_dir = os.path.join(
        '..', 'dataAcquisition', 'databaseBuilding', 'real_validation_rawvb', 'run_20260723_151230'
    )

    base_train_kwargs = {
        'epoch_count' : 50,
        'patience' : 5,
        'seed': 20,
        'model_name' : 'mlp',
        'batch_size' : 64,
    }
    hidden_dims_opts = [(256, 128, 64), (256, 128), (128, 64, 32), (256, 128, 256), (128, 256, 128)]
    dropout_opts = [0.01, 0.005, 0.001]
    model_kwargs_opts = [
        { 'hidden_dims' : hd, 'dropout' : d, 'activation' : 'leaky_relu'}
        for hd in hidden_dims_opts
        for d in dropout_opts
    ]
    lr_opts = [3e-4, 1e-3, 3e-3]
    weight_decay_opts = [1e-5, 1e-4, 1e-3]
    param_grid = {
        'model_kwargs' : model_kwargs_opts,
        'lr' : lr_opts,
        'weight_decay' : weight_decay_opts,
    }
    sweep_result = sweep_hyperparams(
        data_run = os.path.basename(prepared_data_dir),
        param_grid = param_grid,
        real_run_dir = real_run_dir,
        base_train_kwargs = base_train_kwargs
    )

    out_dir = 'sweeps'
    os.makedirs(out_dir, exist_ok=True)
    now = datetime.now()
    out_path = os.path.join(out_dir, f"sweep_{now.strftime('%Y%m%d_%H%M%S')}.json")
    with open(out_path, 'w') as f:
        json.dump(sweep_result, f, indent=2)
    print('Saved sweep results to:', out_path)