# Keep calibration, ranking and evaluation separate

[Project guide](../README.md) · [Text records](text-data.md) · [Precision search](precision-search.md)

Use a single directory to bind the dataset and partition rule to a run.
A complete token sequence always belongs to one role, even when two
records apply different scoring masks to that sequence.

| Role | Who reads it | What affects the result |
| --- | --- | --- |
| `fit` | `profile-stock`, `pack-stock` and `budget-stock` | Every consumed token, including the prompt |
| `ranking` | `budget-stock` | Selected next-token targets used to rank the candidates |
| `held_out` | `score-stock` and the final check in `budget-stock` | Selected targets after the precision choice is fixed |
| `held_out` | `smooth-stock` | Positions used to compare floating-point predictions before dense export |

## Build a pinned split

Start in `byte-run` from the [decoder walkthrough](stock-models.md#run-the-whole-pipeline).
The decoder uses one token per UTF-8 byte. The following records exercise
different prompt lengths, scripts and score masks. This checks data routing
and counts. No arithmetic accuracy is assumed.

```sh
python - <<'PY'
import json
from pathlib import Path

records = []
for n in range(60):
    prompt = f"{n} + 1 = " if n % 2 == 0 else f"{n} 加一是 "
    records.append({"text": prompt + str(n + 1), "score_from": len(prompt)})
records.append({"text": records[0]["text"], "score_from": 0})
Path("sums.jsonl").write_text(
    "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
    encoding="utf-8",
)
PY
slatequant prepare-text sums.jsonl sums.tokens \
  --config dense/config.json --utf8-bytes > sums-prepared.json
slatequant split-tokens sums.tokens parts --config dense/config.json \
  --shares 6 2 2 --seed 1024 > split.json
slatequant verify-token-split parts \
  --expect-manifest-sha256 ed2a65918e7b8fa6a940a86ea3f19833ea93fc9fb5b271c8d9c5131fd8f824d3 \
  > verified.json
```

The extra record changes the first prompt's scoring mask. The two copies
stay together and both count. Changing the order of records preserves role
assignments and can change file digests, window order and reservoir samples.

```python
import json
from hashlib import sha256
from pathlib import Path

from slatequant import iter_stock_token_documents

def read(name):
    return json.loads(Path(name).read_bytes())

report = read("split.json")
assert report == read("verified.json")
assert report["input_sha256"] == read("sums-prepared.json")["output"]["sha256"]
assert report["manifest_sha256"] == sha256(Path("parts/manifest.json").read_bytes()).hexdigest()
owners = {}
for role, name in report["files"].items():
    stream = Path("parts") / name
    count = report["outputs"][role]
    assert sha256(stream.read_bytes()).hexdigest() == count["sha256"]
    rows = list(iter_stock_token_documents(stream, vocabulary_size=256))
    assert len(rows) == count["documents"]
    for row in rows:
        ids = tuple(row.tokens)
        assert owners.setdefault(ids, role) == role
assert len(owners) == 60 and report["input_lines"] == 61
assert {key: value["documents"] for key, value in report["outputs"].items()} == {
    "fit": 36, "ranking": 13, "held_out": 12,
}
```

## Pool disjoint windows

Collect the first 20 fit windows and the remaining 16 in separate runs.
Each command checks the full split. Only the requested windows reach
the decoder. The second command asks for up to 64 windows and records
where the input actually ends. The ranges refer to the fit file alone.

```sh
slatequant profile-stock dense sums-first.ap --token-split parts \
  --expect-split-sha256 ed2a65918e7b8fa6a940a86ea3f19833ea93fc9fb5b271c8d9c5131fd8f824d3 \
  --block 0 --smoothing-only --context-size 32 --max-windows 20 > sums-first.json
slatequant profile-stock dense sums-last.ap --token-split parts \
  --expect-split-sha256 ed2a65918e7b8fa6a940a86ea3f19833ea93fc9fb5b271c8d9c5131fd8f824d3 \
  --block 0 --smoothing-only --context-size 32 --start-window 20 \
  --max-windows 64 > sums-last.json
slatequant merge-profiles sums.ap sums-first.ap sums-last.ap > sums-profile.json
slatequant inspect-profiles sums.ap > sums-inspected.json
```

```python
import json
from pathlib import Path

import torch
from slatequant import inspect_stock_model, load_input_profiles, profile_stock_inputs

def read(name):
    return json.loads(Path(name).read_bytes())

assert read("sums-first.json")["window_ranges"] == [[0, 20]]
assert read("sums-last.json")["window_ranges"] == [[20, 36]]
pooled = read("sums-profile.json")
assert pooled == read("sums-inspected.json")
assert pooled["window_ranges"] == [[0, 36]]
model_id = inspect_stock_model("dense", verify_weights=True)["model_sha256"]
assert pooled["model_sha256"] == model_id
assert all(item.origin.model_sha256 == model_id for item in load_input_profiles("sums.ap").values())
whole = profile_stock_inputs(
    "dense", token_split="parts", context_size=32, max_windows=64,
    blocks=[0], smoothing_only=True, expected_split_sha256=pooled["token_split_sha256"],
    expected_model_sha256=model_id,
)
for name, item in load_input_profiles("sums.ap").items():
    assert item.origin == whole[name].origin
    assert item.origin.windows == item.calls == 36
    assert torch.equal(item.peaks, whole[name].peaks)
    torch.testing.assert_close(item.rms, whole[name].rms, rtol=1e-12, atol=0)
```

## Choose precision, then measure the saved checkpoint

Measure a single GPT-2 projection, use its profile to keep two columns in
floating point and evaluate both integer formats. A limit of 64 windows
covers the largest partition here. The largest document contains 15 tokens.
The available precision choices and the **partition** seed are fixed
separately from the **calibration** seed.

```sh
python - <<'PY'
import json
from pathlib import Path

menu = {
    f"w{b}a{b}": {"bits": b, "activation_bits": b, "keep": 2, "group_size": 32}
    for b in (4, 8)
}
Path("sums-menu.json").write_text(json.dumps(menu), encoding="utf-8")
PY
slatequant estimate-stock dense --with-source \
  --menu sums-menu.json --layer transformer.h.0.attn.c_attn \
  --input-profile sums.ap > sums-estimate.json
slatequant budget-stock dense --token-split parts \
  --expect-split-sha256 ed2a65918e7b8fa6a940a86ea3f19833ea93fc9fb5b271c8d9c5131fd8f824d3 \
  --menu sums-menu.json --layer transformer.h.0.attn.c_attn \
  --input-profile sums.ap --max-model-bytes 150000 \
  --search joint --max-trials 2 --seed 1294 --workload sums \
  --context-size 32 --max-windows 64 --output sums.qmc > sums-search.json
slatequant score-stock sums.qmc dense/config.json --token-split parts \
  --expect-split-sha256 ed2a65918e7b8fa6a940a86ea3f19833ea93fc9fb5b271c8d9c5131fd8f824d3 \
  --reference dense --workload sums --context-size 32 \
  --max-logit-bytes 1536 > sums-score.json
```

```python
import json
from pathlib import Path

def read(name):
    return json.loads(Path(name).read_bytes())

split = read("verified.json")
profile = read("sums-profile.json")
estimate = read("sums-estimate.json")
plan = read("sums-search.json")
score = read("sums-score.json")
for result in (profile, plan, score):
    assert result["token_split_sha256"] == split["manifest_sha256"]
assert profile["token_split_role"] == "fit"
assert estimate["source"]["model_sha256"] == plan["model_sha256"]
assert estimate["source"]["input_profiles"] == plan["input_profiles"]
assert estimate["minimum_model_bytes"] == plan["minimum_model_bytes"]
assert estimate["maximum_model_bytes"] >= plan["measured_model_bytes"]
assert plan["checkpoint_sha256"] == score["checkpoint_sha256"]
assert plan["input_profiles"]["window_ranges"] == [[0, 36]]
assert plan["input_profiles"]["token_split_sha256"] == profile["token_split_sha256"]
assert plan["input_profiles"]["model_sha256"] == profile["model_sha256"]
assert profile["layers"]["transformer.h.0.attn.c_attn"]["rows"] == 457
assert plan["status"] == "selected" and plan["checkpoint"]["published"]
assert plan["search_complete"] and len(plan["trials"]) == 2
assert plan["streams"]["fit"]["tokens"] == split["outputs"]["fit"]["tokens"]
for role in ("ranking", "held_out"):
    assert plan["streams"][role]["targets"] == split["outputs"][role]["scored_tokens"]
assert score["token_split_role"] == "held_out"
assert score["documents"] == 12
assert score["scored_tokens"] == plan["streams"]["held_out"]["targets"] == 26
assert score["logit_blocks"]["peak_logit_bytes"] <= 1536
print(plan["allocation"], score["comparison"]["mean_nll_delta"])
```

The selected model is measured on the same held-out targets twice, once
during selection's final check and once after reloading. Tune only on the
ranking data. If a held-out result changes your design, reserve fresh data
for the next final measurement.

## Check a separate dense export

The same two profiles cover all direct consumers of the block's normalization
layers. The following independent [smoothing check](stock-smoothing.md)
compares all vocabulary entries at each of the 26 held-out target positions.
The calibration file pins the split and the original decoder automatically.
Only the dense source and the saved profile enter the channel calculation.

```sh
slatequant smooth-stock dense sums.ap sums-balanced --block 0 \
  --token-split parts --context-size 32 --atol 0.000002 --rtol 0.00002 \
  > sums-balanced.json
```

```python
import json
from pathlib import Path

report = json.loads(Path("sums-balanced.json").read_bytes())
fit = report["profile_origin"]
check = report["validation"]
assert fit["model_sha256"] == json.loads(Path("sums-profile.json").read_bytes())["model_sha256"]
assert fit["token_split_role"] == "fit" and fit["window_ranges"] == [[0, 36]]
assert check["token_split_role"] == "held_out" and check["scored_tokens"] == 26
assert check["token_split_sha256"] == fit["token_split_sha256"]
assert report["status"] == "exported" and check["outside_tolerance"] == 0
```

## Use your own documents

- Prepare a separate corpus that was excluded from training. Use a tokenizer
  matching the decoder. The vocabulary check covers ID ranges and cannot tell
  apart two tokenizers with different mappings of the same size.
- Use `--shares 9 0 1` for fixed precision. This omits `ranking.jsonl`.
  The syntax is `slatequant pack-stock dense output.qmc --token-split parts
  --all-blocks --context-size 32`. A three-way split also works for packing.
- Store the resulting `manifest_sha256` with your run settings. Replace the
  digest in these commands whenever the input or split changes intentionally.
  Profiles collected with `--token-split` embed the digest, context size
  and fit ranges. A different split is rejected when the profile is used
  with `--token-split` again. A plain JSONL path carries no manifest.
- Keep reports and model files **outside** the split directory. The reader
  rejects extra entries. It checks all enabled files, their contents and
  their roles before serving the first window. `--max-split-bytes` limits the
  combined uncompressed token file sizes. `--max-windows` limits model work.
- `--expect-input-sha256` checks the decompressed token JSONL digest. During
  verification it compares against the stored input identity. To independently
  recompute the input digest, read the original token file. To tie the role
  files to an earlier run, use a trusted manifest digest.

## Routing rule

Each distinct sequence is assigned independently. Shares are weights,
so a small dataset can have counts far from the requested proportions.
An enabled role without usable data stops publication. Keep complete
documents together before tokenization if related passages, different
answers to one question or alternate encodings must stay in the same set.
The routing rule detects exact token sequences only.

Use `TokenSplit.role(document)` to reproduce the assignment. The router
hashes the ASCII tag `slatequant.tokens.v1` followed by one zero byte, the unsigned little-endian 64-bit seed and
the token IDs as signed little-endian 64-bit integers. Interpret the first
eight bytes of SHA-256 as an unsigned big-endian integer. Multiply by the
sum of the three shares and shift right by 64. The resulting integer falls
in the consecutive half-open ranges for fit, ranking and held-out data.
