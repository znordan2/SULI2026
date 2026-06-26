# save_one_shot.py
#
# This routine will grab the VB data, then downsample it
# to only one time segment. This is done so one can run their own
# routines with a much smaller save file (aka loads faster)
#
# Written by Jeffrey Herfindal, July 4, 2023
#
#
# Example call:
# python3 save_one_shot.py 184840
#

import os
import sys

sys.path.insert(0, os.pardir)

import classes.class_recon


def runner(shot):
    """
    Definition will:
    1. Grab the data
    2. Correct offset, apply new calibration, filter the data
    3. Downsample data based off of EFIT/ZIPFIT timing
    4. Find ne, Te, rho, etc. along each chord.
    5. Save the data
    """

    test_recon = classes.class_recon.Recon(
        shot,
        config_file="config_save_shot.yaml",
        runner=False,
    )

    test_recon._signal_data_handler()
    test_recon._setup_profiles()
    test_recon._setup_signals()

    # --- Save the downsampled signals
    # test_recon.save_processed_signals()


# --------- --------- --------- ---------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("shot", type=int)
    args = parser.parse_args()

    runner(shot=args.shot)
