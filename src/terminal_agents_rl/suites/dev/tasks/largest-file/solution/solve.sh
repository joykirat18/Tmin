#!/bin/sh
set -eu
ls -S /workspace/blobs | head -n 1 | tr -d ' \n' > /workspace/answer.txt
