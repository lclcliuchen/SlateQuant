# Model integration

[Project guide](../README.md) · [Local decoder workflow](stock-models.md)

## Bind a bundle to a model

Use dotted PyTorch child paths as the bundle keys. After loading the bundle,
validate its targets before changing the model.

```python
from slatequant import load_bundle, plan_projection_bindings

model.eval()
plan = plan_projection_bindings(model, load_bundle("model.sqpack"))
for binding in plan.bindings:
    print(binding.name, binding.paths)
plan.apply()
```

Targets must be plain, unhooked FP32 `torch.nn.Linear` or stock Transformers
`Conv1D` and `FalconLinear` projections in a CPU model. Packed shapes and
bias presence must match. Applying the plan sets the registered
children in place, leaving untouched children as they are.
Use the model on the CPU or move the entire bound model and inputs to the
same CUDA device for inference.

A shared module takes one bundle entry and gets one replacement at all of
its registered paths. The binder rejects a layer whose `Parameter` object
is also registered by a distinct module.
The plan copies the packed tensors and checks that the targets and aliases
still match before replacing anything. Configure the model before starting
concurrent inference.

### Pack stock GPT-2 projections

Stock GPT-2 stores Conv1D weights in input-by-output order. The binding
and calibration APIs handle that orientation using the original model
paths. Install the `stock` extra to work with GPT-2.

```python
from slatequant import LayerCalibrationOptions, calibrate_model, plan_projection_bindings

path = "transformer.h.0.attn.c_attn"
result = calibrate_model(
    gpt2,
    {path: LayerCalibrationOptions(bits=4, activation_bits=8, group_size=64)},
    fit_token_batches,
)
plan_projection_bindings(gpt2.eval(), result.projections).apply()
```

This also works with progressive calibration, causal evaluation and
mixed-precision budget selection. To pack a projection without a fit
stream, pass the stock layer to `PackedProjection.from_linear`.

### Pack stock OPT and Falcon projections

Use the original projection paths with the same calibration API. For OPT,
`model.decoder.layers.0.self_attn.q_proj` selects a standard Linear query
projection. A configured `model.decoder.project_in` can bridge a narrower
token embedding to the decoder width. For Falcon,
`transformer.h.0.self_attention.query_key_value` selects the fused QKV
projection. FalconLinear uses output-by-input weights and preserves the
original fused output width. The checkpoint records the stock source
type, including the distinction between FalconLinear and Linear.

### Save and restore a packed model

Use a model checkpoint to save the bound projections together with the
remaining registered parameters and buffers. Construct the same dense
architecture, including its configuration and weight ties, before loading.

```python
from slatequant.checkpoint import load_model_checkpoint, save_model_checkpoint

save_model_checkpoint("model.qmc", model)
restored = load_model_checkpoint("model.qmc", build_same_dense_model())
```

Loading returns an isolated CPU model in evaluation mode. It verifies the
registered module hierarchy, alias groups, tensor dtypes and shapes, packed
projection invariants, exact byte count, and payload checksum. Tied tensor
objects and shared projection paths keep their identities within the restored
model. Checkpoints made from stock Conv1D or FalconLinear targets load
against the corresponding architecture. A new stock Mistral checkpoint
also records the attention window, context, rotary settings and KV
geometry so loading can verify the supplied configuration. The caller's
template is untouched on success and failure.

The checkpoint stores a bounded JSON manifest, little-endian tensor bytes,
and a SHA-256 checksum. Payloads stream in 1 MiB chunks with a configurable
`max_tensor_bytes` limit. The template supplies architecture code, configuration,
and any unregistered state. Registered tensors must be contiguous CPU tensors
with a supported Boolean, integer, or floating-point dtype. Distinct views
sharing storage require separate tensors before export. Use `save_bundle`
and `load_bundle` for projection-only files.

### Store checkpoints in shards

Save directly to a new shard directory or split an existing portable
checkpoint. The shards contain the original checkpoint byte stream.
The directory manifest records their order, sizes and SHA-256 hashes.
SlateQuant publishes the complete directory with an atomic exclusive rename
after all shards have been written. The destination filesystem must
support that operation.

```python
from slatequant import load_model_checkpoint, save_sharded_model_checkpoint

save_sharded_model_checkpoint("model-shards", model, max_shard_bytes=64 * 1024**2)
restored = load_model_checkpoint("model-shards", dense_template)
```

```sh
python -m slatequant shard-checkpoint model.qmc model-shards --max-shard-bytes 67108864
python -m slatequant inspect model-shards
```

The loader validates inventory, individual shard hashes, the complete
stream hash and the original checkpoint checksum. Reads and writes
cross shard boundaries without assembling a single file in memory or on
disk. The caller's template remains untouched. The restored model and
its tensors still need to fit in CPU memory.

### Stream cached greedy decoding

Use a local GPT-2, Llama, OPT, Falcon, or Mistral `config.json` and a JSON
array of token IDs.
The command loads the portable checkpoint into the stock architecture
and writes one JSON line per generated token.

```sh
python -m slatequant decode model.qmc config.json prompt.json \
  --max-new-tokens 16 --prefill-chunk-size 32
```

The command uses the built-in model classes, local configuration, and
eager or SDPA attention. Install the `stock` extra. The Python
path accepts an independently
constructed or restored FP32 CPU model in evaluation mode.
Pass `model-shards` in place of `model.qmc` to read a shard directory.

```python
from slatequant import iter_cached_greedy, load_model_checkpoint

model = load_model_checkpoint("model.qmc", dense_template)
for step in iter_cached_greedy(
    model, token_ids, max_new_tokens=16, prefill_chunk_size=32
):
    print(step.token_id, step.cache_bytes)
```

Prefill processes one prompt chunk at a time. Each continuation step
reuses the model's KV cache and forwards one token. The prompt and requested
continuation must fit the configured context. `max_cache_bytes` limits
the logical key/value tensor payload. In the verified Transformers
4.57.6 runtime, legacy Falcon MQA stores one key/value head. Falcon's
new decoder stores the expanded attention-head count even when its fused
projection has fewer key/value groups. The CLI also accepts separate
`--max-template-bytes` and `--max-tensor-bytes` limits for the template
and checkpoint payload. Set `--max-shard-bytes` to cap each input shard.
The API supports optional EOS token IDs and
per-step logits. It expects a single unpadded prompt.

Stock Mistral uses its native sliding cache when `sliding_window` is set
to at least two. In Transformers 4.57.6 a window of size `W` keeps up to
`W - 1` prior token entries between calls. SlateQuant tracks the absolute
position across eviction and compacts the retained cache backing
tensors. `cached_tokens` reports the retained KV length, and `position`
reports the absolute output position. The cache limit covers the
retained tensors. Temporary prefill allocations still depend on the
prefill chunk size. Setting `sliding_window` to null uses the full
context cache.
