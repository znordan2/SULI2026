#!/usr/bin/env python
"""Find DIII-D shots matching shot-number, duration, and flattop-Ip criteria.

Criteria:
  - shot number > MIN_SHOT
  - total plasma duration > MIN_DURATION_S seconds
  - |Ip| stays above FLATTOP_IP_A for at least MIN_FLATTOP_S seconds, contiguously

Duration and flattop are derived from the PTDATA 'ip' trace itself (d3drdb has
no duration/flattop column), so this does one SQL query to get a cheap
candidate shot list, then a Pipeline fetch of 'ip' per shot to evaluate the
physics criteria.

Usage (on-site, direct MDSplus/d3drdb access -- no FDP remote-archive setup needed):
    /fusion/projects/codes/conda/omega/envs_public/toksearch_env/bin/python3 \\
        find_flattop_shots.py --limit 50 --workers 8
"""
import argparse
import os

# pymssql (used by connect_d3drdb below) fails TDS version negotiation
# against d3drdb.gat.com without this set -- must be set before the
# connection is opened, not just before the query runs.
os.environ.setdefault('TDSVER', '7.0')

import numpy as np
import pandas as pd

from toksearch import Pipeline
from toksearch_d3d import PtDataSignal
from toksearch.sql.mssql import connect_d3drdb

MIN_SHOT = 190000
PLASMA_FLOOR_A = 1.0e5      # 100 kA noise floor marking "plasma present"
FLATTOP_IP_A = 0.5e6        # 0.5 MA flattop threshold
MIN_DURATION_S = 4.0        # total plasma duration required
MIN_FLATTOP_S = 0.5         # contiguous time above FLATTOP_IP_A required


def get_candidate_shots(min_shot=MIN_SHOT):
    """Shots after `min_shot` classified as 'plasma' in d3drdb.

    Canonical shot-type classification lives in shots_type, not shots.shot_type.
    """
    query = f"""
        SELECT s.shot FROM shots s
        JOIN shots_type st ON s.shot = st.shot
        WHERE st.shot_type = 'plasma' AND s.shot > {int(min_shot)}
    """
    with connect_d3drdb() as conn:
        df = pd.read_sql(query, conn)
    return sorted(df['shot'].tolist())


def longest_true_run_seconds(times_s, mask):
    """Duration (s) of the longest contiguous run where `mask` is True."""
    idx = np.where(mask)[0]
    if idx.size < 2:
        return 0.0
    splits = np.where(np.diff(idx) != 1)[0] + 1
    best = 0.0
    for group in np.split(idx, splits):
        if group.size < 2:
            continue
        best = max(best, times_s[group[-1]] - times_s[group[0]])
    return best


def build_pipeline(shots):
    pipeline = Pipeline(shots)
    pipeline.fetch('ip', PtDataSignal('ip'))

    @pipeline.map
    def compute_criteria(rec):
        ip = np.asarray(rec['ip']['data'], dtype=float)
        times_s = np.asarray(rec['ip']['times'], dtype=float) / 1000.0  # ms -> s

        plasma_idx = np.where(np.abs(ip) > PLASMA_FLOOR_A)[0]
        duration_s = (
            times_s[plasma_idx[-1]] - times_s[plasma_idx[0]]
            if plasma_idx.size else 0.0
        )

        flattop_s = longest_true_run_seconds(times_s, np.abs(ip) > FLATTOP_IP_A)

        rec['duration_s'] = float(duration_s)
        rec['flattop_s'] = float(flattop_s)
        rec['max_ip_MA'] = float(np.max(np.abs(ip)) / 1e6) if ip.size else 0.0
        rec['passes'] = bool(
            duration_s > MIN_DURATION_S and flattop_s >= MIN_FLATTOP_S
        )

    pipeline.keep(['duration_s', 'flattop_s', 'max_ip_MA', 'passes'])
    return pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--min-shot', type=int, default=MIN_SHOT)
    parser.add_argument(
        '--limit', type=int, default=None,
        help='only test the first N candidate shots (useful for a quick run)',
    )
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--out', default='matching_shots.csv')
    args = parser.parse_args()

    shots = get_candidate_shots(args.min_shot)
    if args.limit:
        shots = shots[:args.limit]
    print(f'{len(shots)} candidate plasma shots after {args.min_shot}')

    pipeline = build_pipeline(shots)
    records = pipeline.compute_multiprocessing(num_workers=args.workers)

    df = pd.DataFrame([dict(r) for r in records])
    matched = df[df['passes']]
    matched.to_csv(args.out, index=False)
    print(f'{len(matched)}/{len(df)} fetched shots matched -> {args.out}')


if __name__ == '__main__':
    main()