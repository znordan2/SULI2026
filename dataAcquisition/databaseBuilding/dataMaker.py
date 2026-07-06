import numpy as np
import pandas as pd
import distributions
import os

def make_synthetic_profile_data(n_samples, seed, Te_path, ne_path):
    os.makedirs('synthetic', exist_ok= True)
    pdist = distributions.profileDistribution(Te_path, ne_path)
    new_Te, new_ne = pdist.sample_profiles(n_samples, seed)
