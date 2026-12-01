#!/bin/sh
set -eu
wc -l < /workspace/data.txt | tr -d ' \n' > /workspace/answer.txt
