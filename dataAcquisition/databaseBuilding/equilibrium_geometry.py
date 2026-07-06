import sys
from pathlib import Path
parent_dir = str(Path(__file__).resolve().parent.parent)
sys.path.append(parent_dir)
from d3ddata import d3dsignal
import numpy as np
from scipy.integrate import cumulative_trapezoid
import os
def _pull_frozen_geom(shot_num = 180000):
    os.makedirs('frozen_geometry', exist_ok=True)
    qpsi_sig = d3dsignal(shot_num, tag = 'QPSI')
    qpsi = qpsi_sig.data['data']
    R_grid = d3dsignal(shot_num, tag = 'R').data['data']
    Z_grid = d3dsignal(shot_num, tag = 'Z').data['data']
    psin = d3dsignal(shot_num, tag = "PSIN").data['data']
    it = (qpsi.shape[0]) // 2
    TF = cumulative_trapezoid(np.abs(qpsi), psin, initial = 0, axis =1 )
    rho_tor = np.sqrt(TF / TF[:, [-1]])[it]
    psirz = d3dsignal(shot_num, tag = 'PSIRZ').data['data']
    psi_axis = d3dsignal(shot_num, tag = 'SSIMAG').data['data']
    psi_bdry = d3dsignal(shot_num, tag = 'SSIBRY').data['data']
    psin_2d = (psirz[it] - psi_axis[it]) / (psi_bdry[it] - psi_axis[it])
    names = ['R_grid', "Z_grid", "psin", "psin2d", "rho_tor"]
    arrs = [R_grid, Z_grid, psin, psin_2d, rho_tor]
    for name, arr in zip(names, arrs):
        p = os.path.join('frozen_geometry', name + '.npy')
        np.save(p, arr)
    with open("frozen_geometry/shot_num.txt", 'w') as f:
        f.write(str(shot_num))
        f.close()


if __name__ == '__main__':
    _pull_frozen_geom()