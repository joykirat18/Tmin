#!/bin/sh
# Verifier: writes 1.0 to /logs/verifier/reward.txt on success, 0.0 otherwise.
mkdir -p /logs/verifier

check() {
    expected="$(tail -n +2 /workspace/sales.csv | cut -d, -f2 | paste -sd+ | bc)"
    actual="$(tr -d ' \n' < /workspace/answer.txt 2>/dev/null || true)"
    [ "$actual" = "$expected" ]
}

if check > /logs/verifier/output.txt 2>&1; then
    printf 1 > /logs/verifier/reward.txt
    exit 0
fi
printf 0 > /logs/verifier/reward.txt
exit 1
