# SULI2026
Work completed during 2026 SULI internship at General Atomics/DIII-D.

The primary goal of this internship is to develop ML models to evaluate effective impurity concentration (Zeff) profiles in magnetically confined plasma using diagnostic
measurements like visual (VB) Bremsstrahlung and Thomson scattering measurements. This will allow Zeff profiles to observed in real time during operation, improving diagnostics and informing plasma control systems

### Cherab for Synthetic Data (started 06/16/26)

I am developing a pipeline for generating synthetic VB data to use for training and testing models. This is being done using the fusion spectroscopy modeling code cherab. Code used for this is stored in the `cherabSyntheticData` directory.


### FreeGS for generat EFIT Equilibrium files (started 06/18/26)

FreeGS is a python package used for solving the Grad-Shafranov equation to create a magnetic equilibrium for other plasma properties to be estimated. It gives info about fields and shaping of the plasma. In this, I am using to take the already made DIII-D example equilibrium file so that the simulated data.
