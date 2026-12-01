#!/bin/sh
set -eu
tail -n +2 /workspace/sales.csv | cut -d, -f2 | paste -sd+ | bc | tr -d ' \n' > /workspace/answer.txt
