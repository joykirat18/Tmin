#!/bin/sh
set -eu
sed -i 's/^def answer()$/def answer():/' /workspace/script.py
