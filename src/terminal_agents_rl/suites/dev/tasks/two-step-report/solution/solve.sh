#!/bin/sh
set -eu
python3 - <<'PY' > /workspace/answer.txt
import collections, json

totals = collections.Counter()
for line in open("/workspace/events.jsonl"):
    row = json.loads(line)
    totals[row["user"]] += row["bytes"]
user, total = totals.most_common(1)[0]
print(f"{user} {total}", end="")
PY
