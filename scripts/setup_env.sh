#!/usr/bin/env bash
# Build the two Python environments TMin needs, natively (no container).
#
#   scripts/setup_env.sh [cu130|cu129] [DEST]
#
#   DEST/venv           this project (`terminal-agent` CLI, evaluation, analysis)
#   DEST/prime-rl-venv  prime-rl (trainer, vLLM, orchestrator) with this project and the
#                       sandbox-broker client installed into it; every training run uses it
#
# cu130 (default) installs the lock as is and needs an NVIDIA driver >= 580.
# cu129 swaps in the CUDA 12.9 builds of the same versions, for 570-series drivers.
# Locked versions: torch 2.13.0, vLLM 0.28.0, flash-attn 2.8.3, transformers 5.6.2.
#
# Afterwards:  export PRIME_RL_VENV=DEST/prime-rl-venv
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cu="${1:-cu130}"
dest="$(realpath -m "${2:-${repo}/.venvs/${cu}}")"
broker="${repo}/third_party/docker-sandbox-broker"

case "${cu}" in cu130 | cu129) ;; *) echo "usage: $0 [cu130|cu129] [DEST]" >&2; exit 2 ;; esac
command -v uv >/dev/null || { echo "uv is required: https://docs.astral.sh/uv/" >&2; exit 1; }
# prime-rl's lockfile needs uv >= 0.11.1 (its pyproject's required-version); older uv fails with
# "Failed to parse uv.lock". Upgrade with `uv self update` or the installer.
uv_version="$(uv --version | awk '{print $2}')"
if [ "$(printf '%s\n' 0.11.1 "${uv_version}" | sort -V | head -1)" != 0.11.1 ]; then
    echo "uv ${uv_version} is too old: prime-rl needs uv >= 0.11.1 (run 'uv self update')" >&2
    exit 1
fi
[ -f "${repo}/third_party/prime-rl/pyproject.toml" ] && [ -f "${broker}/pyproject.toml" ] || {
    echo "submodules missing: run: git -c url.\"https://github.com/\".insteadOf=git@github.com: submodule update --init --recursive" >&2
    exit 1
}

proj_venv="${dest}/venv"
prime_venv="${dest}/prime-rl-venv"
mkdir -p "${dest}"

uv venv --managed-python --python 3.12 "${proj_venv}"
UV_PROJECT_ENVIRONMENT="${proj_venv}" uv sync --frozen --project "${repo}"

uv venv --managed-python --python 3.12 "${prime_venv}"
UV_PROJECT_ENVIRONMENT="${prime_venv}" \
    uv sync --frozen --all-extras --project "${repo}/third_party/prime-rl"
uv pip install --python "${prime_venv}/bin/python" pytest-describe==3.2.0

# The broker client, at the pinned submodule commit, in both environments.
for venv in "${proj_venv}" "${prime_venv}"; do
    uv pip install --python "${venv}/bin/python" --no-deps "${broker}"
done

if [ "${cu}" = cu129 ]; then
    uv pip uninstall --python "${prime_venv}/bin/python" \
        flash-attn flash-attn-3 flash-attn-4 deep-ep deep-gemm nixl nixl-cu13 \
        nvidia-cudnn-cu13 nvidia-cusparselt-cu13 nvidia-nccl-cu13 nvidia-nvshmem-cu13 \
        nvidia-cutlass-dsl-libs-cu13 cuda-toolkit \
        nvidia-cublas nvidia-cuda-cccl nvidia-cuda-crt nvidia-cuda-cupti nvidia-cuda-nvcc \
        nvidia-cuda-nvdisasm nvidia-cuda-nvrtc nvidia-cuda-runtime nvidia-cufft nvidia-cufile \
        nvidia-curand nvidia-cusolver nvidia-cusparse nvidia-nvjitlink nvidia-nvtx nvidia-nvvm || true
    uv pip install --python "${prime_venv}/bin/python" --index-strategy unsafe-best-match \
        --extra-index-url "https://download.pytorch.org/whl/${cu}" \
        "torch==2.13.0+${cu}" "torchvision==0.28.0+${cu}" "torchaudio==2.11.0+${cu}" \
        "vllm @ https://github.com/vllm-project/vllm/releases/download/v0.28.0/vllm-0.28.0+${cu}-cp38-abi3-manylinux_2_28_x86_64.whl" \
        "flash-attn @ https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.47/flash_attn-2.8.3+cu126torch2.13-cp312-cp312-linux_x86_64.whl" \
        nvidia-cutlass-dsl-libs-cu12==4.6.2 \
        "nvidia-cuda-nvcc-cu12==12.9.*" "nvidia-cuda-runtime-cu12==12.9.*"
    uv pip install --python "${prime_venv}/bin/python" --no-deps \
        "prime-kernels @ https://github.com/PrimeIntellect-ai/prime-kernels/releases/download/v0.1.1/prime_kernels-0.1.0+cu130torch2.13.0-cp312-cp312-linux_x86_64.whl"
    uv pip install --python "${proj_venv}/bin/python" --index-strategy unsafe-best-match \
        --extra-index-url "https://download.pytorch.org/whl/${cu}" "torch==2.13.0+${cu}"
fi

# This project, editable, into prime-rl's environment: its plugins (harness, taskset,
# DPPO loss, streaming pool, judges) are imported by prime-rl at run time.
uv pip install --python "${prime_venv}/bin/python" --no-deps --editable "${repo}"

"${prime_venv}/bin/python" - <<'PY'
import torch, vllm, flash_attn, docker_sandbox_broker, terminal_agents_rl
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("vllm", vllm.__version__, "flash_attn", flash_attn.__version__)
PY
echo "environments ready in ${dest}"
echo "export PRIME_RL_VENV=${prime_venv}"
