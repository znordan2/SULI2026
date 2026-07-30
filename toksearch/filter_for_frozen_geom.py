import numpy as np

SEED = int(1e3)

shot_nums_v2 = np.load('shot_nums_v2.npy')
features = np.load('equilibrium_features_v2.npz')['features']

train_shots = np.load('../dataAcquisition/shot_splits.npz')['train_shots']

finite_mask = np.isfinite(features).all(axis = 1)
good_shots = np.unique(shot_nums_v2[finite_mask])
good_train_shots = np.intersect1d(good_shots, train_shots)

rng = np.random.default_rng(seed = SEED)
pool_shots = rng.choice(good_train_shots, size = 100, replace= False)



print(pool_shots)
np.save('shots_for_frozen_geom', arr = pool_shots)