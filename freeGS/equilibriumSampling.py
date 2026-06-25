import freegs
from freeqdsk import geqdsk
import numpy as np
import os
from tqdm import tqdm
import matplotlib.pyplot as plt

def generateEquilibriumDIIID(
        paxis = 159811,
        Ip = -1533632,
        vacf = -3.231962138124,
        xpoints = [(1.285, -1.176), (1.2, 1.0)],
        isoflux = [(1.285, -1.176, 1.2, 1.2)],
        output_path = "diiid.geqdsk",
        nx = 129, ny = 129):
    tokamak = freegs.machine.DIIID()
    eq = freegs.Equilibrium(
        tokamak=tokamak,
        Rmin = 0.1, Rmax = 2.8,
        Zmin = -1.8, Zmax = 1.8,
        nx = nx, ny = ny
    )
    profiles = freegs.jtor.ConstrainPaxisIp(eq, paxis, Ip, vacf)
    constrain = freegs.control.constrain(xpoints, gamma=1e-12, isoflux= isoflux)
    freegs.solve(eq, profiles, constrain, show = False)
    psi_n, q = eq.q()
    if q[0] < 0.3:
        raise ValueError(f"q(0) = {q[0]:.3f}")
    with open(output_path, "w") as f:
        geqdsk.write(eq, f)
    out_dict = {
        "path": output_path,
        "Ip": eq.plasmaCurrent(),
        "paxis": eq.pressure(0.0),
        "beta_p" : eq.poloidalBeta(),
        "volume" : eq.plasmaVolume()
    }
    return out_dict

def sampleParamsDIIID(n_samples, seed = 1000):
    rng = np.random.default_rng(seed)
    param_list = []
    for i in range(n_samples):
        params = {
            'paxis' :rng.uniform(159811/1.25, 159811*1.25),
            "Ip" : rng.uniform(-2e6, -1e6),
            'vacf': rng.uniform(-3.4, -3),
            'xpoints': [(rng.uniform(1.2, 1.35), rng.uniform(-1.25, -1.10)), (1.2, 1.0)]
        }
        param_list.append(params)
    return param_list

def plotGeqdsk(path):
    tokamak = freegs.machine.DIIID()
    with open(path, 'r') as f:
        eq_data = geqdsk.read(f)
    print(dir(eq_data))

    R = eq_data.r_grid
    print(R.shape)
    Z = eq_data.z_grid
    psi = eq_data.psirz
    q = eq_data.qpsi

    fig, axes = plt.subplots(1,2, figsize = (10,6))
    axes[0].contour(R, Z, psi, levels = 20)
    axes[0].plot(eq_data.rbbbs, eq_data.zbbbs, 'r-', linewidth = 2, label = 'boundary')
    axes[0].set_aspect('equal')
    axes[0].set_xlabel("R (m)")
    axes[0].set_ylabel('Z(m)')
    axes[0].set_title(f"Flux surfaces : {path}")
    psi_n = np.linspace(0, 1, len(q))
    axes[1].plot(psi_n, q)
    axes[1].set_xlabel(r'Normalised $\psi$')
    axes[1].set_ylabel("Safety Factor q")
    axes[1].set_title("q profile")
    axes[1].grid()

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    os.makedirs("test_geqdsk_files", exist_ok = True)
    samples = sampleParamsDIIID(10, 45)

    results = []
    # for i, params in enumerate(tqdm(samples)):
    #     output_path = f"test_geqdsk_files/diiid_{i:04d}.geqdsk"

    #     try:
    #         result = generateEquilibriumDIIID(
    #             paxis = params['paxis'],
    #             Ip = params['Ip'],
    #             vacf = params['vacf'],
    #             xpoints = params['xpoints'],
    #             output_path= output_path
    #         )
    #         results.append(result)
    #         success_string = f"Iteration {i} Success"
    #         print()
    #         print(success_string)
    #         print('-' * len(success_string))
    #         print(f"Ip : {result['Ip']:.3e}")
    #         print(f"paxis : {result['paxis']:.3e}")
    #         print(f"beta_p : {result['beta_p']:.3e}")

            
    #     except Exception as e:
    #         print(f" Failed: {e}")
    #         continue
    plotGeqdsk("test_geqdsk_files/diiid_0004.geqdsk")
    plotGeqdsk('diiid.geqdsk')
