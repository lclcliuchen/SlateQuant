# Check a decoder before loading it

Start in `byte-run` after the [offline training example](stock-models.md#run-the-whole-pipeline).
The same commands work on a local GPT-2, Llama, Mistral, OPT or Falcon
directory. Replace `dense` with its path. The numerical assertions below
use the two-layer byte model.

## Size the job from file headers

```sh
slatequant inspect-stock dense > inventory.json
```

The command binds file entries to a model on the PyTorch meta device.
It checks the index, offsets, dimensions, data types, required keys and
byte budgets. It creates no CPU copy of the weights. An inventory with
`payload_verified` set to `false` says nothing about the stored values.

| Field | What it counts |
| --- | --- |
| `safetensors.file_bytes` | Local weight files, including their headers. The JSON config and index are separate. |
| `safetensors.tensor_bytes` | Every tensor in the files, including any repeated copies of tied weights. |
| `template.state_bytes` | Unique objects in the loaded state. A half-precision file may expand to 32-bit parameters. |
| `template.registered_bytes` | All parameters and buffers, including nonpersistent attention buffers. |
| `geometry.key_value_bytes_per_token` | Key and value data for one new token across all layers of one sequence. |
| `geometry.max_retained_key_value_bytes` | Cache data retained at the context limit, accounting for a sliding window when applicable. |

```python
import json
from pathlib import Path

report = json.loads(Path("inventory.json").read_text(encoding="utf-8"))
disk, memory = report["safetensors"], report["template"]
assert not report["payload_verified"]
assert disk["file_bytes"] == disk["tensor_bytes"] + disk["header_bytes"]
assert memory["registered_bytes"] == memory["parameter_bytes"] + memory["buffer_bytes"]
assert memory["state_names"] == memory["state_objects"] + 1

geometry = report["geometry"]
assert geometry["key_value_bytes_per_token"] == 2 * 2 * 4 * 8 * 4
assert geometry["max_retained_key_value_bytes"] == 64 * 512
print("Weight files", disk["file_bytes"])
print("Loaded parameters and buffers", memory["registered_bytes"])
print("Retained KV data for eight sequences", 8 * geometry["max_retained_key_value_bytes"])
```

Use `--max-tensor-bytes` for the serialized payload (default 32 GiB)
and `--max-template-bytes` for registered tensors (default 4 GiB).
Both limits are inclusive. Neither bounds process memory. Leave room for
Python, the runtime, temporary activations, cache growth and the outputs
you plan to retain.

## Verify the weights and reuse the result

```sh
slatequant inspect-stock dense --verify-weights --details > stock-verified.json
```

Verification streams each tensor, checks finite values and compares any
copies of a shared parameter. `--details` adds one row per logical tensor
with the names used by the model, its loaded size and each stored location.
Offsets are in bytes from the beginning of the named file, including the
eight-byte length prefix and the full header. A header-only detail report
omits the hashes of the tensor values.

```python
import json
from pathlib import Path

from slatequant import load_stock_model

checked = json.loads(Path("stock-verified.json").read_text(encoding="utf-8"))
assert checked["payload_verified"]
model = load_stock_model("dense", expected_model_sha256=checked["model_sha256"])
rows = checked["tensors"]
assert sum(item["template_bytes"] for item in rows) == checked["template"]["state_bytes"]
shared = next(item for item in rows if "lm_head.weight" in item["names"])
assert shared["names"] == ["lm_head.weight", "transformer.wte.weight"]
assert model.lm_head.weight is model.transformer.wte.weight
print("Shared embedding", shared["locations"])
```

Keep the expected digest separately from the weight directory. On a later
run, pass it to `--expect-model-sha256` to require a full scan and fail on
a mismatch. The Python loader checks the same digest while filling the
CPU model in one pass. Trust depends on where you obtained the expected
digest. A first scan alone cannot establish who produced the files.

## Reproduce a model digest

The identifier covers the complete parsed configuration and one record for
each logical tensor. Physical file names, header padding, embedded file
metadata and shard boundaries can change. A repeated tied weight can be
omitted under one of its names if the other copy is present. The verifier
requires every stored copy to have the same dtype and bytes.

Both JSON hashes use Python's `json.dumps` with the exact options below.
The per-tensor digest covers the original little-endian tensor bytes in
row-major order, before any widening. Stored precision and signed zeros
therefore matter. Array order is significant. Tensor groups are sorted by
their sorted list of names. Group names include omitted aliases.

```python
import hashlib
import json
from pathlib import Path


from slatequant.stock_import import STOCK_SOURCE_SCHEMA


def digest(value):
    encoded = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


report = json.loads(Path("stock-verified.json").read_bytes())
config = json.loads(Path("dense/config.json").read_bytes())
assert report["config_sha256"] == digest(config)

rows = sorted(report["tensors"], key=lambda row: row["names"])
manifest = {
    "schema": STOCK_SOURCE_SCHEMA,
    "config_sha256": digest(config),
    "tensors": [
        {key: row[key] for key in ("names", "dtype", "shape", "sha256")}
        for row in rows
    ],
}
assert digest(manifest) == report["model_sha256"]
```

This calculation reproduces the digest from a verified inventory. To
detect corruption in the actual files, scan them again with a trusted
`--expect-model-sha256`. The model digest does not cover the tokenizer,
the input corpus, package versions or a packed output checkpoint.

## Shard generations

A Safetensors index can point to a complete TorchArchive export. The
directory name is `model-shards-` followed by 64 lowercase hex digits.
Its members run from `model-00001-of-00004.safetensors` through
`model-00004-of-00004.safetensors` for a four-file export. Every member
must belong to that one directory. Flat indexes still work. Combining
the two layouts, skipping an ordinal, supplying a link or nesting another
directory fails before allocation.

For these exports, `inspect-stock` reports the directory suffix in
`shard_generation.sha256` and sets `verified` to false on a header scan.
Use `--verify-weights` to stream each shard, hashing the length prefix,
header including padding, and raw tensor payload. The generation digest
is SHA-256 over the concatenated **binary** SHA-256 digests of the files
in ordinal order. It excludes the index and configuration. A mismatched
generation stops both full inspection and loading.

The generation changes when you repack the same tensors into different
files. Pin the independent `model_sha256` from a trusted decoder with
`--expect-model-sha256` to require the same logical weights, shared
parameters and configuration across layouts.
