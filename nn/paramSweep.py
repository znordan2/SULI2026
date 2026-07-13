from runnerNN import sweep_hyperparams
import os
import json
from datetime import datetime
import numpy as np

if __name__ == '__main__':
    prepared_data_dir = os.path.join('prepared_data', 'run_20260709_171516')
    
    base_train_kwargs = {
        'weight_decay' : 1e-4,
        'epoch_count' : 50,
        'patience' : 5,
        'seed': 20,
        'model_name' : 'mlp',
        'lr': 1e-3,
        'batch_size' : 32,
    }
    hidden_dims_opts = [(256, 128, 64), (256, 128), (128, 64, 32), (256, 128, 64, 32)]
    dropout_opts = list(np.linspace(0.01, 0.1, 6))
    model_kwargs_opts = [
        {'input_dim' : 36, 'output_dim' : 1, 'hidden_dims' : hd, 'dropout' : d, 'activation' : 'leaky_relu'}
        for hd in hidden_dims_opts
        for d in dropout_opts
    ]
    param_grid = {
        'model_kwargs' : model_kwargs_opts
    }
    sweep_result = sweep_hyperparams(
        data_run = os.path.basename(prepared_data_dir),
        param_grid = param_grid,
        base_train_kwargs = base_train_kwargs
    )

    out_dir = 'sweeps'
    os.makedirs(out_dir, exist_ok=True)
    now = datetime.now()
    out_path = os.path.join(out_dir, f"sweep_{now.strftime('%Y%m%d_%H%M%S')}.json")
    with open(out_path, 'w') as f:
        json.dump(sweep_result, f, indent=2)
    print('Saved sweep results to:', out_path)