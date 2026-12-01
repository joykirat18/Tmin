#!/bin/sh
# Verifier: writes 1.0 to /logs/verifier/reward.txt on success, 0.0 otherwise.
mkdir -p /logs/verifier

TOTALS="import collections,json;t=collections.Counter()
for line in open('/workspace/events.jsonl'):
    r=json.loads(line);t[r['user']]+=r['bytes']
u,n=t.most_common(1)[0];print(u,n)"

check() {
    expected="$(printf '%s' "$TOTALS" | python3 -)"
    actual="$(tr -d '\n' < /workspace/answer.txt 2>/dev/null | sed 's/  */ /g; s/^ //; s/ $//')"
    [ "$actual" = "$expected" ]
}

if check > /logs/verifier/output.txt 2>&1; then
    printf 1 > /logs/verifier/reward.txt
    exit 0
fi
printf 0 > /logs/verifier/reward.txt
exit 1
