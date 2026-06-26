# run_one_shot_save_zeff.py
#
# This script will run the Zeff program for one shot and save
# the h5 file to a given directory.
#
#

# zeff_runner.py
# This is the main program to calculate Zeff in the plasma using data
# from the VB and CER diagnostics
#
#
# Example call routine:
#
# python run_one_shot_save_zeff.py 191460 -save_dir '/Users/abc/Desktop/'
#


# 4. make presentation highlighting Ernst's shots (184837, 184839, 184840)
# Shots below 1.0, 184947


# TODO Jan 23:
# Program seems to work fine-ish now now that the mantle is just reconstructing the emissivity, but
# the zeff can be below 1 for several shots and I don't know why (perhaps the profile is hollow?).
# Maybe this can be solved with a more accurate Te and ne profiles? Or is this phenomena real?
#
# Next: The inboard reconstructions are just... bad. re-evulate what R values are being used and
# maybe include a chord or two on the other side of the magnetic axis


import classes.class_recon


def runner(
    shot,
    config="config_general.yaml",
    plot=False,
    plot_signals=False,
    compare_with_cer=False,
    save_dir="",
):
    """
    Definition will preform a basic Zeff reconstruction on the VB data.
    This program will also generate some nice plots to mess around with.
    """

    recon = classes.class_recon.Recon(shot, runner=True, config_file=config)

    if plot:
        recon.plot_recon(compare_with_cer=compare_with_cer)
    if plot_signals:
        recon.plot_signals(compare_with_cer=compare_with_cer)

    recon.info["SAVE_DATA_PATH"] = args.save_dir
    recon.save_zeff_h5()


# --------- --------- --------- ---------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run the ZEFF program on VB data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("shot", help="Shot number", type=int)
    parser.add_argument("-plot", action="store_true", default=False)
    parser.add_argument("-plot_signals", action="store_true", default=False)
    parser.add_argument("-cer", action="store_true", default=False)
    parser.add_argument("-config", default="config_general.yaml", type=str)
    parser.add_argument("-save_dir", type=str, default="")
    args = parser.parse_args()

    if len(args.save_dir) > 0:
        runner(
            shot=args.shot,
            config=args.config,
            plot=args.plot,
            plot_signals=args.plot_signals,
            compare_with_cer=args.cer,
            save_dir=args.save_dir,
        )

    else:
        print(f"ERROR: Please enter a save directory! -save_dir '/Users/, etc..'")
