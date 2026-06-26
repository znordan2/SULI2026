#!/bin/csh
#
#  Rerun VB data (spectroscopy tree) for all shots
#  in a specified range in ascending order.
#
#   <script> <min_shot> <max_shot>
#
set shot=$1
set last_shot=$2

while ( $shot <= $last_shot )
   echo $shot
   ./vb_btshot.sh $shot
   @ shot++
end
