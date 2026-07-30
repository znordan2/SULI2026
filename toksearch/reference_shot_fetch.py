import numpy as np
import os
os.environ.setdefault('TDSVER', '7.0')
from toksearch import Pipeline, MdsSignal


REF_SHOT = 180000
def fetch_ref_shot(shot):
    pipe = Pipeline([shot])
    pipe.fetch('qpsi', MdsSignal(r'\EFIT01::QPSI', 'EFIT01', location='remote://atlas.gat.com'))
    pipe.fetch('kappa', MdsSignal(r'\EFIT01::KAPPA', 'EFIT01', location='remote://atlas.gat.com'))
    pipe.fetch('tritop', MdsSignal(r'\EFIT01::TRITOP', 'EFIT01', location='remote://atlas.gat.com'))
    pipe.fetch('tribot', MdsSignal(r'\EFIT01::TRIBOT', 'EFIT01', location='remote://atlas.gat.com'))
    pipe.keep(['qpsi', 'kappa', 'tritop', 'tribot'])
    return pipe.compute_serial()[0]

def grab_values(r):
    it = np.asarray(r['qpsi']['data']).shape[0] // 2
    kappa_ref = np.asarray(r['kappa']['data'])[it]
    tritop_ref = np.asarray(r['tritop']['data'])[it]
    tribot_ref = np.asarray(r['tribot']['data'])[it]

    return {
        'KAPPA' : kappa_ref,
        'TRIBOT' : tribot_ref,
        'TRITOP' : tritop_ref
    }

def save_values(grab_output):
    np.savez('reference_shot_params', **grab_output)

if __name__ == '__main__':
    r = fetch_ref_shot(REF_SHOT)
    grab_output = grab_values(r)
    save_values(grab_output)