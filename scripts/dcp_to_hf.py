"""Write a servable bf16 model from a prime-rl trainer checkpoint (DCP), on CPU, one shard at a time.

    python scripts/dcp_to_hf.py CHECKPOINT_DIR REFERENCE_WEIGHTS_DIR OUT_DIR

Servable weights are normally kept by scripts/save_broadcasts.py, which copies every Nth weight
broadcast; a step in between (or one whose broadcast prime-rl has already rotated out) exists only
as a trainer checkpoint. For a dense model the checkpoint's `app.model.<name>` tensors use the
Hugging Face names unchanged (prime-rl's convert_to_hf is the identity for Qwen3.5/3.6), so this:

- reads the checkpoint's metadata and checks its model keys are exactly REFERENCE_WEIGHTS_DIR's;
- for each shard of the reference's model.safetensors.index.json, loads only that shard's tensors
  from the checkpoint (fp32, a few GB at a time, no process group), casts them to the reference's
  dtype and writes the shard under the same file name;
- copies the reference's other files (config, tokenizer, chat template) and its index.

REFERENCE_WEIGHTS_DIR is another servable save of the same run (same model, same layout). The output
is written as OUT_DIR.partial and renamed when complete. Optimizer state is never read.
"""

import json
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner

PREFIX = "app.model."


def main(ckpt: Path, ref: Path, out: Path) -> None:
    trainer = ckpt / "trainer"
    reader = FileSystemReader(str(trainer))
    meta = reader.read_metadata().state_dict_metadata
    index = json.loads((ref / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = index["weight_map"]
    model_keys = {k[len(PREFIX) :] for k in meta if k.startswith(PREFIX)}
    if model_keys != set(weight_map):
        missing, extra = set(weight_map) - model_keys, model_keys - set(weight_map)
        raise SystemExit(f"key mismatch: {len(missing)} missing, {len(extra)} extra")
    shards: dict[str, list[str]] = {}
    for name, shard in weight_map.items():
        shards.setdefault(shard, []).append(name)

    partial = out.with_name(out.name + ".partial")
    partial.mkdir(parents=True, exist_ok=True)
    for i, (shard, names) in enumerate(sorted(shards.items()), 1):
        if (partial / shard).exists():
            print(f"[{i}/{len(shards)}] {shard} already written", flush=True)
            continue
        with safe_open(str(ref / shard), framework="pt") as f:
            dtypes = {n: f.get_slice(n).get_dtype() for n in names}
        state = {
            PREFIX + n: torch.empty(tuple(meta[PREFIX + n].size), dtype=torch.float32)
            for n in names
        }
        start = time.time()
        dcp.load(
            state,
            storage_reader=reader,
            planner=DefaultLoadPlanner(allow_partial_load=True),
            no_dist=True,
        )
        tensors = {}
        for n in names:
            dtype = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}[dtypes[n]]
            tensors[n] = state.pop(PREFIX + n).to(dtype).contiguous()
        save_file(tensors, str(partial / f".{shard}.tmp"), metadata={"format": "pt"})
        (partial / f".{shard}.tmp").rename(partial / shard)
        print(
            f"[{i}/{len(shards)}] {shard}: {len(names)} tensors in {time.time() - start:.0f}s",
            flush=True,
        )
        del tensors

    for source in ref.iterdir():
        if (
            source.is_file()
            and not source.name.endswith(".safetensors")
            and source.name != "REPAIRED.txt"
        ):
            shutil.copy2(source, partial / source.name)
    (partial / "CONVERTED.txt").write_text(
        f"Converted from the trainer checkpoint {ckpt} by scripts/dcp_to_hf.py; non-weight files and\n"
        f"shard layout from {ref}.\n"
    )
    partial.rename(out)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
