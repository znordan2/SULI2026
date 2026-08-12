# SULI2026
Work completed during 2026 SULI internship at General Atomics/DIII-D.

The primary goal of this internship is to develop ML models to evaluate effective impurity concentration (Zeff) profiles in magnetically confined plasma using diagnostic
measurements like visual (VB) Bremsstrahlung and Thomson scattering measurements. This will allow Zeff profiles to observed in real time during operation, improving diagnostics and informing plasma control systems

### Cherab for Synthetic Data (started 06/16/26)

I am developing a pipeline for generating synthetic VB data to use for training and testing models. This is being done using the fusion spectroscopy modeling code cherab. Code used for this is stored in the `cherabSyntheticData` directory.


### FreeGS for generat EFIT Equilibrium files (started 06/18/26)

FreeGS is a python package used for solving the Grad-Shafranov equation to create a magnetic equilibrium for other plasma properties to be estimated. It gives info about fields and shaping of the plasma. In this, I am using to take the already made DIII-D example equilibrium file so that the simulated data.


### Data Acquisition

The bulk of the project involves training lightweight neural networks on synthetic profile and VB data source from the DIII-D shot database. MDSPlus is scraped for profiles, geometric data, and other quantities from shot 190000 until the most recent shots. The electron temperature and density profiles from ZIPFIT put through PCA, and through spatial points from rho = 0 to rho = 1, 100 multivariate Gaussian KDES are drawn over profiles. A seperate KDE is drawn over the ZEFF value present in the specroscopy tree which acts as a core averaged Zeff. Profiles and Zeff values are drawn from these, and then used to compute the expected VB brightness from the filterscope array on DIII-D. Afterwards, the synthetic ZIPFIT profiles are perturbed using statistics from the Thomson scattering data, which match the synthetic profiles closer to TS profiles. These are all saved in synthetic data sets. A portion of the database (30% of shots) are not used to make synthetic profiles, and are set aside for validation and testing.


### Neural Net Training
Synthetic datasets are prepared by log z-scoring the data, and subsampled to only feed a few profile points around the core. VB channels are also subsampled to the reliable ones (typically 7-12) which also lie near the core. MLPs and Heteroscedastic MLPS are trained on this prepared dataset, and then validated against subsets of the held out real shot data. Primary results come in the form of scatter plots that display the predicted core-averaged Zeff and the label with error bars.