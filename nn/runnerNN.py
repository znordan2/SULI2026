import prepare_dataset
import train
import evaluate
import validate_real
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

def sweep_hyperparams(data_run, param_grid, real_run_dir, base_train_kwargs = None, data_dir = 'prepared_data'):
    """Trains every combo in param_grid, ranking each by its performance
    against real (measured) VB validation data rather than the synthetic
    test split -- real_run_dir must point to a val_shots-restricted
    real_validation_rawvb run, not the test_shots one, since using the
    test_shots run here would mean picking a "winner" using the same data
    later reserved for the final held-out check.
    """
    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())
    combos = [dict(zip(param_names, combo)) for combo in itertools.product(*param_values)]
    base_train_kwargs = base_train_kwargs or {}
    results = []
    for combo in combos:
        train_kwargs = {**base_train_kwargs, **combo}
        train_result = train.train_model(data_run, data_dir = data_dir, **train_kwargs)
        real_result = validate_real.validate_real(train_result['run_dir'], real_run_dir, data_dir = data_dir, make_plots = False)
        results.append({
            **combo,
            **real_result['shot_metrics'],
            'run_dir' : train_result['run_dir']
        })
    return results

def train_ensemble(data_run, n_models = 5, base_train_kwargs = None, seeds = None):
    seeds = seeds if seeds is not None else list(range(n_models))
    base_train_kwargs = base_train_kwargs or {}
    assert n_models == len(seeds)
    models = []
    run_dirs = []
    for n, seed in enumerate(seeds):
        model_output = train.train_model(data_run, model_name = 'heteroscedastic_mlp', seed = seed, **base_train_kwargs)
        models.append(model_output['model'])
        run_dirs.append(model_output['run_dir'])
    return {'models': models, 'run_dirs': run_dirs}


if __name__ == '__main__':
    synth_run_dirs = ['../dataAcquisition/databaseBuilding/synthetic_testing_data/run_20260721_113355']
    real_Te_path = '../toksearch/Te_profiles_v2.npy'
    real_ne_path = '../toksearch/ne_profiles_v2.npy'

    vb_noise_model_path = os.path.join(
    '..', 'dataAcquisition', 'databaseBuilding', 'vb_noise_model', 'run_20260728_175508')


    prepare_kwargs = {
        'test_frac': 0.15,
        'val_frac': 0.15,
        'seed': 1000,
        'zeff_bounds': (1,10),
        'vb_channels' : list(range(7,13)),
        'ne_percentiles' : (0.0001,99.9)
    }

    train_kwargs = {
        'model_name' : 'heteroscedastic_mlp',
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

    # ensemble_train = train_ensemble(data_run = 'run_20260804_135904',
    #     base_train_kwargs = {
    #         'loss_fn': 'gaussian_nll',
    #         'model_kwargs': {'hidden_dims': (128, 256, 128), 'dropout': 0.001, 'activation': 'leaky_relu'},
    #         'batch_size': 32,
    #         'lr': 3e-4,
    #         'weight_decay': 1e-5,
    #         'epoch_count': 50,
    #         'patience': 5,
    #         'vb_noise_model_dir': vb_noise_model_path,  # already defined above in __main__
    #     }, n_models= 5, seeds = [5, 60, 3000, 22, 42])
    # real_run_dir = os.path.join('..', 'dataAcquisition', 'databaseBuilding', 'real_validation_rawvb', 'run_20260723_151230')
    # val_result = validate_real.validate_ensemble(ensemble_train['run_dirs'], real_run_dir)
