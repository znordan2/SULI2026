#!/bin/sh
#
# This script runs the VB anlaysis, zeff_runner.py, for a given shot number
# and handles the relevant logfile creation and posting to DAM.
#
#  usage: <script> <shot> 
#

# Setup the correct environment via modules
source /etc/profile.d/modules.sh 
module purge
module load defaults
module load btshot
module swap python python/3.11

# Ensure the shot number is six digits (and uses leading zeroes)
shot=`printf "%06g" $1`
date=`date "+%Y%m%d"`

# Setup the between shot logfile path and filename
logfile_prefix='VB'
logfile_dir=${CSCRATCH}/${USER}/vb
logfile=${logfile_dir}/${logfile_prefix}_${shot}_${date}.log
mkdir -p $logfile_dir
exec > $logfile 2>&1

# Notify DAM that the code is starting
name='\SPECTROSCOPY::TOP.VB.ZEFF:LOADER&nbspSTARTING'
code='vb_btshot.sh'
officer='herfindalj'
cmd="sendpost name=$name shot=$shot code=$code ok=TRUE officer=$officer logfile=$logfile"
$cmd

# Run the code
cd /fusion/projects/diagnostics/vb/VB_d3d/Zeff_code
python3 zeff_runner.py $shot -config config_bt_shot_runner.yaml

# Notify DAM that the code is funished
name='\SPECTROSCOPY::TOP.VB.ZEFF:LOADER&nbspFINISHED'
cmd="sendpost name=$name shot=$shot code=$code ok=TRUE officer=$officer logfile=$logfile"
$cmd

