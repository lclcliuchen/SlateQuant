# Verify a packed checkpoint

Use `slatequant inspect-checkpoint` on a portable model file or its shard
directory. It verifies the complete byte stream without allocating decoder
weights. For dense Safetensors, see [stock inspection](stock-inspection.md).
For a projection bundle, use `slatequant inspect`.

## Check storage against the packer

Start in `byte-run` after the [stock walkthrough](stock-models.md#run-the-whole-pipeline).
Keep the original `fit-report.json` in a trusted location. Choose a new
report filename so the shell cannot truncate an input.

```sh
slatequant inspect-checkpoint packed --details > packed-inventory.json
```

```python
import json
from pathlib import Path

fit = json.loads(Path("fit-report.json").read_text())
report = json.loads(Path("packed-inventory.json").read_text())
assert report["checkpoint_sha256"] == fit["checkpoint_sha256"]
assert report["checkpoint_bytes"] == Path("packed").stat().st_size
assert report["tensor_bytes"] == fit["storage"]["packed_tensor_bytes"]
groups = report["byte_breakdown"]
assert sum(sum(group.values()) for group in groups.values()) == report["tensor_bytes"]
for name, counts in groups.items():
    print(name, counts)
assert report["projections"] == len(fit["layers"])
assert report["layout"]["architecture"] is not None
```

The summary separates registered tensors by dtype and packed projections
by field. A tied embedding appears once in storage. Its `aliases` list
shows each registration. Packed payload includes all padding, scales,
optional 2:4 masks, selected residual columns and bias where present.
Header and checksum bytes are counted separately.

Use `--expect-checkpoint-sha256` with the digest from a trusted packing
report to reject a different, internally consistent file. The digest
covers header, payload and checksum in order. A failed check exits with
status 2 before emitting any JSON. Shell redirection may still create
an empty output file.

## Locate a field across shards

This example uses the Python API to split the model into 8 KiB pieces,
then reads only the fragments for its largest tensor a second time.
Use immutable inputs when reopening shards. The inventory describes
the bytes seen during verification.

```python
import hashlib
import json
import tempfile
from pathlib import Path
from slatequant import inspect_model_checkpoint, shard_model_checkpoint

expected = json.loads(Path("fit-report.json").read_text())["checkpoint_sha256"]
with tempfile.TemporaryDirectory() as work:
    parts = Path(work) / "weights"
    shard_model_checkpoint(
        "packed", parts, max_shard_bytes=8192, expected_checkpoint_sha256=expected
    )
    report = inspect_model_checkpoint(
        parts, details=True, expected_checkpoint_sha256=expected, max_shard_bytes=8192
    )
    fields = report["fields"]
    target = max(range(len(fields)), key=lambda i: fields[i]["bytes"])
    digest = hashlib.sha256()
    consumed = 0
    for shard in report["shards"]:
        for span in shard["fields"]:
            if span["index"] != target:
                continue
            assert span["field_offset"] == consumed
            with (parts / shard["name"]).open("rb") as source:
                source.seek(span["offset"])
                block = source.read(span["bytes"])
            assert len(block) == span["bytes"]
            digest.update(block)
            consumed += len(block)
    assert consumed == fields[target]["bytes"]
    assert digest.hexdigest() == fields[target]["sha256"]
    print(consumed, digest.hexdigest())
```

All offsets are zero-based byte positions. Top-level fields and shards
start at offsets in the complete checkpoint. Within a shard, `offset`
is relative to that file and `field_offset` is relative to the logical
field. Empty tensors have a digest and no physical fragments. The directory
index is separate from `checkpoint_bytes`.

## Limits and interpretation

- `--max-tensor-bytes` bounds total payload, defaulting to 32 GiB.
  `--max-shard-bytes` optionally caps each file in a shard directory.
- The scan reuses at most 1 MiB of payload scratch. Parsed metadata,
  hash state and the report consume additional memory. Omit `--details`
  when field digests and fragment maps are unnecessary.
- Integrity and registration checks run without a decoder. To validate
  tensor values and actual template compatibility, load the checkpoint
  before deployment and run [held-out scoring](stock-models.md).

## Compare two packing runs

To inspect a mixed W4/W8 model against an all-W8 candidate, keep the dense
input, calibration windows, group size and residual count fixed. Use
the same byte-run directory with a fresh `packed-w8` destination.

```sh
slatequant pack-stock dense fit.jsonl packed-w8 \
  --all-blocks --progressive --context-size 64 --max-rows 64 \
  --bits 8 --activation-bits 8 --group-size 32 --weight-method gptq \
  --keep 2 --seed 1294 --max-shard-bytes 8192 > w8-fit.json
slatequant compare-checkpoints packed packed-w8 > w8-changes.json
```

```python
import json
from pathlib import Path

def read(name):
    return json.loads(Path(name).read_text())

reference = read("fit-report.json")
candidate = read("w8-fit.json")
changes = read("w8-changes.json")
assert reference["model_sha256"] == candidate["model_sha256"]
assert changes["reference"]["checkpoint_sha256"] == reference["checkpoint_sha256"]
assert changes["candidate"]["checkpoint_sha256"] == candidate["checkpoint_sha256"]
assert changes["tensor_byte_delta"] > 0
assert changes["layout_changes"] == ["projections"]
assert all(item["kind"] == "projection" for item in changes["field_changes"])
for item in changes["layout_details"]:
    print(item["name"], item["reference"]["shape"]["bits"],
          item["candidate"]["shape"]["bits"])
```

Deltas are candidate minus reference. A packer can alter activation
precision while leaving every weight byte untouched. Inspect
`layout_details` alongside `field_changes`. The latter matches registered
tensors by the first sorted module and attribute. Changing this binding
can appear as a removal and an addition. A field moved by an earlier size
change keeps the same logical identity.

For a release check, pass both `--expect-reference-sha256` and
`--expect-candidate-sha256`. Add `--require-identical` to require the
same complete checkpoint. Repartitioning alone passes this test. With
that flag a difference returns 1 and prints the comparison. An invalid
input or failed digest check returns 2 without a report. Compare
[held-out scores](stock-models.md) to assess prediction quality.
