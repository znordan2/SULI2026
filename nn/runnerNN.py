import prepare_dataset
import train
import evaluate
import os
import itertools

def run_nn_pipeline(synth_run_dirs, real_Te_path, real_ne_path,
                    prepare_kwargs = None, train_kwargs = None, eval_kwargs = None):
    prepare_kwargs = prepare_kwargs or {}
    train_kwargs = train_kwargs or {}
    eval_kwargs = eval_kwargs or {}
    prepared_data_dict = prepare_dataset.prepare_dataset(synth_run_dirs, real_Te_path, real_ne_path,
                                                         **prepare_kwargs)
    prepared_data_path = prepared_data_dict['save_dir']

    train_model_dict = train.train_model(os.path.basename(prepared_data_path), **train_kwargs)
    train_model_output_dir = train_model_dict['run_dir']
    evaluate_result = evaluate.evaluate_model(train_model_output_dir, os.path.dirname(prepared_data_path), **eval_kwargs)
    return {
        'prepared_data_dict': prepared_data_dict,
        'train_model_dict': train_model_dict,
        'evaluate_result' : evaluate_result
    }

def sweep_hyperparams(data_run, param_grid, base_train_kwargs = None, data_dir = 'prepared_data'):
    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())
    combos = [dict(zip(param_names, combo)) for combo in itertools.product(*param_values)]
    base_train_kwargs = base_train_kwargs or {}
    results = []
    for combo in combos:
        train_kwargs = {**base_train_kwargs, **combo}
        train_result = train.train_model(data_run, data_dir = data_dir, **train_kwargs)
        eval_result = evaluate.evaluate_model(train_result['run_dir'], data_dir= data_dir)
        results.append({
            **combo,
            **eval_result['metrics'],
            'run_dir' : train_result['run_dir']
        })
    return results


if __name__ == '__main__':
    synth_run_dirs = ['../dataAcquisition/databaseBuilding/synthetic_testing_data/run_20260721_113355']
    real_Te_path = '../dataAcquisition/Te_profiles.npy'
    real_ne_path = '../dataAcquisition/ne_profiles.npy'

    vb_noise_model_path = os.path.join(
    '..', 'dataAcquisition', 'databaseBuilding', 'vb_noise_model', 'run_20260715_111313')


    prepare_kwargs = {
        'test_frac': 0.15,
        'val_frac': 0.15,
        'seed': 1000,
        'zeff_bounds': (1,10),
        'vb_channels' : list(range(7,13)),
        'ne_percentiles' : (0.0001,99.9)
    }

    train_kwargs = {
        'model_name' : 'mlp',
        'vb_noise_model_dir' : vb_noise_model_path,
        'model_kwargs': {
            'hidden_dims' : (256, 128),
            'dropout' : 0.01
        },
        'batch_size' : 32,
        'lr' : 1e-3,
        'weight_decay' : 1e-4,
        'epoch_count' : 75,
        'patience': 20,
        'seed': 1000
    }
    run_result = run_nn_pipeline(synth_run_dirs, real_Te_path, real_ne_path, prepare_kwargs, train_kwargs)

    print('prepared:', run_result['prepared_data_dict']['save_dir'])
    print('trained:', run_result['train_model_dict']['run_dir'])
    print('metrics:', run_result['evaluate_result']['metrics'])