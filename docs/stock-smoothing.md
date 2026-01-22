# Balance activation ranges before packing

[Project guide](../README.md) · [Input statistics](input-profiles.md) · [Decoder workflow](stock-models.md)

One large input feature can set the activation scale for its entire group.
A decoder can absorb some of that range into the columns of its weights.
This guide changes the parameters of an FP32 decoder, verifies its predictions,
and then fits a separate integer checkpoint. The dense export still uses the
original layer types.

With a [verified split](token-splits.md#check-a-separate-dense-export),
replace `--validate heldout.jsonl` with `--token-split parts`. The command
compares logits on the held-out role and uses the identity embedded in a
verified profile to check the input manifest. The export report records
fit window coverage and the identity used by the final logit comparison.

## Fold and check a byte decoder

Run the [stock decoder example](stock-models.md#run-the-whole-pipeline)
first. Start in `byte-run` on a single CPU thread and keep the original
`dense` directory. This example fixes the smoothing settings before scoring
the held-out file. Use a separate development set if you tune the settings.

```sh
slatequant inspect-smoothing dense --all-blocks > consumers.json
slatequant profile-stock dense fit.jsonl consumers.ap --all-blocks \
  --smoothing-only --context-size 64 --max-profile-bytes 1536 > peaks.json
slatequant smooth-stock dense consumers.ap balanced --all-blocks \
  --alpha 0.5 --max-factor 16 --max-shard-bytes 40000 \
  --validate heldout.jsonl --context-size 64 --stride 32 \
  --atol 0.000002 --rtol 0.00002 > balance.json
slatequant pack-stock balanced fit.jsonl fitted \
  --all-blocks --progressive --int8-down --context-size 64 \
  --max-rows 64 --bits 4 --activation-bits 4 --group-size 32 \
  --weight-method gptq --keep 2 --seed 1294 > fitted.json
slatequant score-stock fitted balanced/config.json heldout.jsonl \
  --reference dense --workload byte-suffix --context-size 64 \
  --stride 32 > after.json
```

Check the exported files and read them back through the Transformers
loader. The final comparison holds the scoring inputs and the packing
options fixed. The original decoder supplies the reference on both runs.

```python
import json
from hashlib import sha256
from pathlib import Path

from transformers import GPT2LMHeadModel

def read(name):
    return json.loads(Path(name).read_text(encoding="utf-8"))

plan = read("consumers.json")
report = read("balance.json")
assert report["status"] == "exported"
assert len(plan["layers"]) == len(report["groups"]) == 4
assert plan["profile_bytes"] == read("peaks.json")["payload_bytes"] == 1536
check = report["validation"]
assert check["scored_tokens"] == 511
assert check["top1_changes"] == check["outside_tolerance"] == 0
export = report["export"]
assert export["shards"] > 1
for item in export["files"]:
    path = Path("balanced") / item["name"]
    assert path.stat().st_size == item["size"]
    assert sha256(path.read_bytes()).hexdigest() == item["sha256"]
    if path.suffix == ".safetensors":
        assert item["size"] <= 40000

model = GPT2LMHeadModel.from_pretrained(
    "balanced", local_files_only=True, use_safetensors=True
)
assert model.lm_head.weight is model.transformer.wte.weight
before, after = read("evaluation.json"), read("after.json")
assert before["scored_tokens"] == after["scored_tokens"] == 511
assert before["dense"]["perplexity"] == after["dense"]["perplexity"]
print("Adjusted channels", sum(row["adjusted"] for row in report["groups"]))
print("Dense maximum logit error", check["max_absolute_error"])
print("Packed perplexities", before["packed"]["perplexity"], after["packed"]["perplexity"])
```

## Which weights change

For channel `j`, let `A` be the peak absolute input and `W` the largest
absolute weight across the corresponding columns of all direct consumers.
The proposed factor is `A ** alpha / W ** (1 - alpha)`. An inactive channel
keeps a factor of one. Both the factor and its reciprocal are capped by
`--max-factor`. The default rounds to a safe power of two. Use
`--scale-mode continuous` to allow intermediate values.

SlateQuant divides the normalization weight and bias by the factor and multiplies
each consuming weight column by the same factor. Biases of the projections
stay fixed. GPT-2 stores its projection matrices transposed. SlateQuant scales
their input dimension in the stored layout.

| Model | Direct consumers |
| --- | --- |
| GPT-2 | Fused attention input and first feed-forward projection |
| Llama and Mistral | Query, key and value share one vector. Gate and up share another. |
| OPT | Query, key, value and the first feed-forward layer in pre-normalized blocks |
| Falcon | Fused attention and first feed-forward layer, grouped by the observed normalization route |

The shape check and a short CPU forward pass run before collecting new
statistics. `--block N` selects a specific block and can be repeated. The
input profile stores 12 bytes per input feature per selected projection.
An existing full profile works if the parameter digests match and all
consumers of a normalization have identical input statistics. Collect new
profiles for subsequent packing on `balanced`. Statistics associated with
the old weights can no longer describe the changed inputs.

## Validation and storage limits

Without `--validate`, the command checks the layer wiring and files only.
With a token file it captures the original logits at scored positions,
applies the change and replays the same windows. The original input IDs and
masks remain in memory. The second pass uses no second copy of the model.
The default check allows zero error and requires the same most likely token.
Each entry must satisfy `abs(new - old) <= atol + rtol * abs(old)`. The
`--allow-top1-change` option keeps counting changed decisions and removes
the requirement for exact agreement on the first choice.

Validation considers up to `--max-windows` windows (32 by default).
Masked windows count toward that limit. One scored position retains four
bytes per vocabulary entry. Each retained window also costs nine bytes
per input token for IDs and the mask. The 64 MiB `--max-reference-bytes`
limit applies separately to the sum of those retained tensors and to
each forward logits matrix. Other model memory and temporary arithmetic
are additional. Include enough scored targets to cover the use case.
A checked set of predictions cannot establish accuracy on other documents.

| Exit | Result |
| --- | --- |
| 0 | Read the export receipt, file sizes and SHA-256 digests on standard output. |
| 1 | `validation_failed` includes the measured errors. The output directory was never created. |
| 2 | Check standard error for configuration, input or storage problems. |

The output contains a model configuration and single or indexed Safetensors.
Keep the tokenizer and any generation settings separately. The shard limit
includes the header and padding. Each tensor must fit in one shard. A new
directory is published after rereading its files and checking the inventory.
If the parent directory cannot be synced after publication, inspect the
reported destination before retrying.
