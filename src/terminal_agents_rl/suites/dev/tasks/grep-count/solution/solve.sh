#!/bin/sh
set -eu
grep -c ERROR /workspace/app.log | tr -d ' \n' > /workspace/answer.txt
