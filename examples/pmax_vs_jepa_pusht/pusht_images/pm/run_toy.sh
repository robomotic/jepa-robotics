#!/bin/bash
# The settings in toy_1992.txt, about half a minute on 8 cores
printf '%s\n' "1 online 10000 .5 1 50 1 thru 2" "1 online 10000 .5 .3 50 1 thru 2" "1 batch 10000 .5 1 50 1 thru 2" "1 batch 10000 .5 .3 50 1 thru 2" \
  "0 batch 10000 .5 1 50 1 thru 2" "1 batch 10000 .5 1 50 1 thru 10" "1 online 10000 .5 1 50 1 thru 10" "1 batch 10000 .5 .3 50 1 thru 10" | xargs -P 8 -L1 python3 toy_1992.py | sort
