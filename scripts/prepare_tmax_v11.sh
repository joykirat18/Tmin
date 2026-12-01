#!/usr/bin/env bash
# Download TMax v1.1 (TMax-Hardened) and convert it into the task tree the training and
# screening configs read: workspace/corpora/tmax-13k-v1.1/tarl-tasks/<task_id>/.
#
#   scripts/prepare_tmax_v11.sh
#
# Layout written under workspace/corpora/tmax-13k-v1.1/:
#   ./                   TMaxxx/tmax-13k-v1.1          @ 777fb9a9 (image manifest, release metadata)
#   harbor/              TMaxxx/tmax-13k-v1.1-harbor   @ 5305c260 (tasks.zip, extracted to tasks/)
#   metadata/            TMaxxx/tmax-13k-v1.1-metadata @ bd6aa1e5 (taxonomy, validation status)
#   tarl-tasks/          13,565 tasks, loadable by the Vanillux v2 taskset
#
# Each task's Dockerfile starts FROM its published image on Docker Hub, which the sandbox
# broker pulls on first use; a full corpus of images is about 4 TB, but a ZPD pool needs only
# a few hundred. Requires the project environment (`uv sync`) for `hf` and pyarrow.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
corpus="${TARL_WORKSPACE:-${repo}/workspace}/corpora/tmax-13k-v1.1"
mkdir -p "${corpus}"
cd "${repo}"

uv run hf download TMaxxx/tmax-13k-v1.1 --repo-type dataset \
    --revision 777fb9a935cc45caa25b0c69cda820d581a472bd --local-dir "${corpus}"
uv run hf download TMaxxx/tmax-13k-v1.1-harbor --repo-type dataset \
    --revision 5305c26042bf4c312fe24cb1b6e3191a0057040a --local-dir "${corpus}/harbor"
uv run hf download TMaxxx/tmax-13k-v1.1-metadata --repo-type dataset \
    --revision bd6aa1e576948162025249e9bcd0401a73573f98 --local-dir "${corpus}/metadata"

if [ ! -d "${corpus}/harbor/tasks" ]; then
    # The release's own extractor checks the archive's checksum and keeps executable bits.
    uv run python "${corpus}/harbor/extract_tasks.py"
fi

uv run python experiments/zpd_screen_4b/convert.py
echo "TMax v1.1 tasks ready: $(find "${corpus}/tarl-tasks" -mindepth 1 -maxdepth 1 -type d | wc -l) in ${corpus}/tarl-tasks"
