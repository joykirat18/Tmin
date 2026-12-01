#!/usr/bin/env bash
# Build the native training environment (no container): a project venv and a prime-rl venv,
# from the locked versions (torch 2.13.0, vLLM 0.28.0, flash-attn 2.8.3, transformers 5.6.2),
# plus pytest-describe and the sandbox-broker client at the broker's pinned commit.
#   cu130  the lock as is (NVIDIA driver >= 580);
#   cu129  the same versions' CUDA 12.9 builds, for 570-series drivers (a recorded deviation).
#
#   bash experiments/one_pass_and_pool_size/native_venv.sh cu130|cu129 [DEST]
#
# DEST defaults to <repo>/.venvs/tmin-<cu>. Point the training scripts at it with
#   export UV_PROJECT_ENVIRONMENT=DEST/venv PRIME_RL_VENV=DEST/prime-rl-venv
# Caches (UV_CACHE_DIR, TMPDIR, XDG_CACHE_HOME, ...) are taken from the environment.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
cu=${1:?cu130 or cu129}
dest=${2:-${repo}/.venvs/tmin-${cu}}
dsb_ref=0068c195d0aea7671a8647d1f0df3ae010cd9cc8

mkdir -p "$dest"

proj_venv="$dest/venv"
prime_venv="$dest/prime-rl-venv"

uv venv --managed-python --python 3.12 "$proj_venv"
UV_PROJECT_ENVIRONMENT="$proj_venv" uv sync --frozen --project "$repo"

uv venv --managed-python --python 3.12 "$prime_venv"
UV_PROJECT_ENVIRONMENT="$prime_venv" \
    uv sync --frozen --all-extras --project "$repo/third_party/prime-rl"
uv pip install --python "$prime_venv/bin/python" pytest-describe==3.2.0

for venv in "$proj_venv" "$prime_venv"; do
    uv pip install --python "$venv/bin/python" --no-deps \
        "git+https://github.com/codezakh/docker-sandbox-broker.git@${dsb_ref}"
done

# CUDA 13 -> 12.9: the same versions, built for a 570-series driver.
if [ "$cu" = cu129 ]; then
uv pip uninstall --python "$prime_venv/bin/python" \
    flash-attn flash-attn-3 flash-attn-4 deep-ep deep-gemm nixl nixl-cu13 \
    nvidia-cudnn-cu13 nvidia-cusparselt-cu13 nvidia-nccl-cu13 nvidia-nvshmem-cu13 \
    nvidia-cutlass-dsl-libs-cu13 cuda-toolkit \
    nvidia-cublas nvidia-cuda-cccl nvidia-cuda-crt nvidia-cuda-cupti nvidia-cuda-nvcc \
    nvidia-cuda-nvdisasm nvidia-cuda-nvrtc nvidia-cuda-runtime nvidia-cufft nvidia-cufile \
    nvidia-curand nvidia-cusolver nvidia-cusparse nvidia-nvjitlink nvidia-nvtx nvidia-nvvm || true
uv pip install --python "$prime_venv/bin/python" --index-strategy unsafe-best-match \
    --extra-index-url "https://download.pytorch.org/whl/${cu}" \
    "torch==2.13.0+${cu}" "torchvision==0.28.0+${cu}" "torchaudio==2.11.0+${cu}" \
    "vllm @ https://github.com/vllm-project/vllm/releases/download/v0.28.0/vllm-0.28.0+${cu}-cp38-abi3-manylinux_2_28_x86_64.whl" \
    "flash-attn @ https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.47/flash_attn-2.8.3+cu126torch2.13-cp312-cp312-linux_x86_64.whl" \
    nvidia-cutlass-dsl-libs-cu12==4.6.2 \
    "nvidia-cuda-nvcc-cu12==12.9.*" "nvidia-cuda-runtime-cu12==12.9.*"
uv pip install --python "$prime_venv/bin/python" --no-deps \
    "prime-kernels @ https://github.com/PrimeIntellect-ai/prime-kernels/releases/download/v0.1.1/prime_kernels-0.1.0+cu130torch2.13.0-cp312-cp312-linux_x86_64.whl"
uv pip install --python "$proj_venv/bin/python" --index-strategy unsafe-best-match \
    --extra-index-url "https://download.pytorch.org/whl/${cu}" "torch==2.13.0+${cu}"
fi

# The project itself, editable, into prime-rl's environment.
uv pip install --python "$prime_venv/bin/python" --no-deps --editable "$repo"

"$prime_venv/bin/python" - <<'PY'
import torch, vllm, flash_attn, docker_sandbox_broker, terminal_agents_rl
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("vllm", vllm.__version__, "flash_attn", flash_attn.__version__)
PY
echo "native $cu environment ready at $dest"
