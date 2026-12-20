"""Oracle: layer 0 activations computed by the official transformers code.

Usage (venv created from tools/requirements.txt):
    tools/.venv/bin/python -I tools/reference.py   # [7, 7] -> data/golden_layer0.safetensors
    tools/.venv/bin/python -I tools/reference.py --tokens 1719,12515,369 \
        --out data/golden_sky_layer0.safetensors

The point is NOT to reimplement the math. We instantiate the real decoder
layer 0 (Qwen4MoeTextDecoderLayer), load the extracted weights, run it on the
4 residual streams and capture intermediate values with hooks, plus the
arguments the layer passes to the delta-rule kernel. Those values are by
definition the reference ones, whatever the code computing them says.

Default sequence: [7, 7], checked by verify.py against `--tokens=7,7`.
Embedding rows: all tokens come from data/embedding.safetensors (rows selected
with tools/extract.py NAME=I,J,K, listed in its rows: metadata).

The MoE block is the real one too: the router, the 256-expert Qwen4MoeTextExperts,
the shared expert and its gate. The expert tensors (3 GB in FP32) are created
with torch.empty, which does not touch memory; only the experts chosen by the
router for the sequence are copied in, from data/moe_experts.safetensors, at
their original index. If the router picks an expert that was not extracted the
script stops before saving: re-run tools/extract.py with the new IDs.

Layers k >= 1 (--layers N runs layers 0..N-1) are the real
Qwen4MoeTextDecoderLayer(config, layer_idx=k), each fed with the previous layer's
output streams, with a fresh recurrent state; one layer is in memory at a time.
Their weights come from the cache directory (--cache, default data/cache, not
versioned): layer{k}.safetensors and experts_layer{k}.safetensors, plus
ngram_layer{k}.safetensors for a layer with a PLE block (layer 1). Build the
cache with tools/prepare_layer.py. The embedding rows, the routed experts and the n-gram rows
may be split across several files: a sequence other than the sky prompt adds files named
embedding.TAG, experts_layer{k}.TAG, ngram_layer{k}.TAG with only what the older files lack
(TAG = sequence_tag(), see tools/prepare_layer.py --tokens). Full-attention layers (config calls them
"indexed_attention": 3, 7, ...) are supported too: they get the position embeddings of
Qwen4MoeTextRotaryEmbedding and the mask of create_compression_mask, built as
Qwen4MoeTextModel.forward does for a forward without cache or padding, and run the
eager attention. See run_full_attention_checks for what is verified on top.
The PLE n-gram hashing is the official Qwen4MoeTextNGramEmbedding.forward; only the
table lookup is replaced by NGramRows, because the table has 160M rows (82 GB in FP32).
`--print-ngram-specs` prints the extract.py specs for the rows the sequence needs.
The layer_multipliers cannot be recomputed (config seed is null): they are
loaded from the checkpoint.

Golden files: `--golden-layers 0,1` chooses which layers are written (default: only
the last one run), named by --out, a pattern with {k} (default
data/golden_layer{k}.safetensors for the sequence 7,7 and
data/golden_sky_layer{k}.safetensors otherwise). `--report-experts FILE` stops
after the router of the last layer and writes its expert IDs (and which are
missing from the cache) as JSON; nothing else is written.

Model head: `--head` (only with --layers 40) runs, after layer 39, the real
Qwen4MoeTextGatedResidual(config, use_combine=False) (the final hyper-connection mixer;
there is no separate final norm) and lm_head (untied, 248320 x 2048 BF16, 1 GB). The
logits are computed by row chunks of lm_head so that no FP32 copy of it (2 GB) exists.
Inputs: CACHE/head.safetensors and CACHE/lm_head.safetensors (tools/prepare_head.py).
Output: data/golden_sky_head.safetensors (--head-out).

Usage examples:
    tools/.venv/bin/python -I tools/reference.py --tokens 1719,12515,369 --layers 3 --golden-layers 0,1,2

Experts implementation: config._experts_implementation is None for a module used
outside PreTrainedModel, so @use_experts_implementation falls back to the plain
eager loop in Qwen4MoeTextExperts.forward (the code that is read in the class).
It is set to "eager" explicitly below, and the oracle asserts it.
"""
import argparse
import gc
import hashlib
import json
import importlib.util
import math
import resource
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers.masking_utils import create_compression_mask
from transformers.models.qwen4_moe import modeling_qwen4_moe as ref
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

ROOT = Path(__file__).resolve().parent.parent
LAYER = "model.language_model.layers.0."
EMBEDDING = "model.language_model.embed_tokens.weight"
EXPERT_TENSORS = (LAYER + "mlp.experts.gate_up_proj", LAYER + "mlp.experts.down_proj")


def sequence_tag(sequence):
    """Short name of a token sequence: first 8 hex digits of the SHA-1 of "A,B,C".

    Files with the extracts of a sequence other than the default one carry it:
    experts_layer{k}.{tag}.safetensors, golden_{tag}_layer{k}.safetensors, ...
    """
    return hashlib.sha1(",".join(map(str, sequence)).encode()).hexdigest()[:8]


def cache_files(cache, stem):
    """CACHE/{stem}.safetensors (if any), then CACHE/{stem}.{tag}.safetensors in name order.

    Partial tensors (rows: metadata) may be split across these files. The exact
    pattern matters: "experts_layer1.*" does not match experts_layer10.safetensors,
    while a prefix glob "experts_layer1*" would.
    """
    plain = cache / f"{stem}.safetensors"
    return ([plain] if plain.exists() else []) + sorted(cache.glob(f"{stem}.*.safetensors"))


def read_rows_metadata(f, name):
    """The original indices of the slices of the partial tensor `name` of an open file."""
    return json.loads(f.metadata()["rows:" + name])


def embedding_row(token, cache=None):
    """Embedding of one token ID: data/embedding.safetensors, then CACHE/embedding.{tag}.safetensors."""
    files = [ROOT / "data/embedding.safetensors"] + cache_files(cache or CACHE, "embedding")
    available = set()
    for path in files:
        with safe_open(path, "pt") as f:
            ids = read_rows_metadata(f, EMBEDDING)
            if token in ids:
                return f.get_tensor(EMBEDDING)[ids.index(token)].float()
            available.update(ids)
    raise SystemExit(f"token {token} not available: {sorted(available)} are the only extracted IDs "
                     "(tools/prepare_layer.py --tokens ... extracts the missing ones)")


def load_weights():
    """Merge the local extracts; BF16 values become FP32 without loss."""
    weights = {}
    for name in ("layer0", "qkv", "gates", "attn_out", "moe_router"):
        weights |= load_file(ROOT / f"data/{name}.safetensors")
    # The shared expert and its gate (the 3D routed experts are loaded by load_experts).
    shared = load_file(ROOT / "data/moe_experts.safetensors")
    weights |= {k: v for k, v in shared.items() if k not in EXPERT_TENSORS}
    return {k: v.float() for k, v in weights.items()}


def expert_files(layer_idx, cache):
    """The files that hold routed experts of a layer. Layer 0: data/moe_experts.safetensors
    (also has the shared expert) plus CACHE/experts_layer0.{tag}.safetensors; layers >= 1:
    CACHE/experts_layer{k}.safetensors plus CACHE/experts_layer{k}.{tag}.safetensors."""
    base = [ROOT / "data/moe_experts.safetensors"] if layer_idx == 0 else []
    return base + cache_files(cache, f"experts_layer{layer_idx}")


def load_experts(layer, paths=(ROOT / "data/moe_experts.safetensors",), expert_tensors=EXPERT_TENSORS):
    """Copy the extracted experts into their original indices of the 256-expert tensors.

    The experts may be split across several files (`paths`). Returns the set of
    extracted expert IDs. The other slices stay uninitialized (never touched): the
    caller must check that the router only picks extracted ones.
    """
    available = set()
    for path in paths:
        file_ids = None
        with safe_open(path, "pt") as f:
            for name in expert_tensors:
                ids = read_rows_metadata(f, name)
                assert file_ids is None or file_ids == ids, "gate_up_proj and down_proj rows differ"
                file_ids = ids
                param = getattr(layer.mlp.experts, name.rsplit(".", 1)[1])
                slices = f.get_tensor(name)                    # [k, ...] BF16
                assert slices.shape[1:] == param.shape[1:], (name, slices.shape, param.shape)
                for row, expert in enumerate(ids):
                    param.data[expert] = slices[row].float()   # BF16 -> FP32 without loss
        available.update(file_ids)
    return available


def load_module(module, weights, prefix, loaded_apart):
    """Load the weights with that prefix; every weight must be loaded, here or apart."""
    state = {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
    result = module.load_state_dict(state, strict=False)
    assert not result.unexpected_keys, result.unexpected_keys
    # Strict: the only weights not in `weights` are the ones loaded apart
    # (the two big expert tensors, copied slice by slice).
    stray = [k for k in result.missing_keys if k not in loaded_apart]
    assert not stray, stray
    return module.eval()


CACHE = ROOT / "data/cache"


def layer_prefix(k):
    return f"model.language_model.layers.{k}."


def ple_prefix(k):
    return layer_prefix(k) + "ple.ple_embedding."


class MissingNGramRows(Exception):
    """Raised by NGramRows with the extract.py specs that fetch the missing rows."""

    def __init__(self, missing, specs, rows_per_shard):
        self.missing, self.specs, self.rows_per_shard = missing, specs, rows_per_shard
        super().__init__(f"{len(missing)} n-gram rows missing")


class NGramRows(torch.nn.Module):
    """Stands in for the 160M-row `ngram_embedding` table of the real module.

    The hashing (the official Qwen4MoeTextNGramEmbedding.forward) runs unchanged
    and calls this module with the global row indices `ngram_ids`; they are
    recorded here. The rows come from CACHE/ngram_layer{k}[.tag].safetensors, which
    hold a few rows of each of the 128 shard tensors (transformers concatenates
    the shards along dim 0 in order, so global row r is row r % rows_per_shard of
    shard r // rows_per_shard). Rows that were not extracted raise MissingNGramRows.
    """

    def __init__(self, rows_per_shard, paths, layer_idx):
        super().__init__()
        self.rows_per_shard, self.layer_idx = rows_per_shard, layer_idx
        # The reference reads `ngram_embedding.weight.device`; an empty CPU tensor answers it.
        self.weight = torch.empty(0)
        self.table = {}                                    # global row -> [128] FP32
        self.recorded = []
        for path in paths:
            with safe_open(path, "pt") as f:
                for name in f.keys():
                    shard = int(name.rsplit(".shard_", 1)[1].split(".")[0])
                    local = read_rows_metadata(f, name)
                    data = f.get_tensor(name)              # BF16 [k, 128]
                    for i, row in enumerate(local):
                        self.table[shard * rows_per_shard + row] = data[i].float()

    def forward(self, ngram_ids):
        self.recorded.append(ngram_ids.detach().clone())
        wanted = sorted(set(ngram_ids.flatten().tolist()))
        missing = [r for r in wanted if r not in self.table]
        if missing:
            by_shard = {}
            for r in missing:                              # only what no file has
                by_shard.setdefault(r // self.rows_per_shard, []).append(r % self.rows_per_shard)
            table = ple_prefix(self.layer_idx) + "ngram_embedding.shard_{}.weight"
            specs = [table.format(s) + "=" + ",".join(map(str, rows))
                     for s, rows in sorted(by_shard.items())]
            raise MissingNGramRows(missing, specs, self.rows_per_shard)
        return torch.stack([torch.stack([self.table[r] for r in seq.tolist()])
                            for seq in ngram_ids.flatten(0, 1)]).unflatten(0, ngram_ids.shape[:2])


def build_layer(config, layer_idx):
    """The real decoder layer. The PLE table (if any) is created on the meta device."""
    config._experts_implementation = "eager"
    real_embedding = torch.nn.Embedding
    # nn.Embedding would allocate and randomly initialize 82 GB; on "meta" it is free.
    torch.nn.Embedding = lambda *a, **k: real_embedding(*a, device="meta", **k)
    seed = config.seed
    config.seed = 0   # only so that __init__ can build layer_multipliers; replaced by the checkpoint's
    try:
        layer = ref.Qwen4MoeTextDecoderLayer(config, layer_idx=layer_idx)
    finally:
        torch.nn.Embedding = real_embedding
        config.seed = seed
    assert layer.mlp.experts.config._experts_implementation == "eager"
    return layer


def attach_ngram_rows(layer, config, layer_idx, cache):
    """Replace the meta table with NGramRows; returns it."""
    emb = layer.ple.ple_embedding
    total, dim = emb.ngram_embedding.weight.shape
    assert emb.ngram_embedding.weight.device.type == "meta" and dim == 128
    assert total % config.split_ngram_parts == 0
    rows_per_shard = total // config.split_ngram_parts
    emb.ngram_embedding = NGramRows(rows_per_shard, cache_files(cache, f"ngram_layer{layer_idx}"), layer_idx)
    return emb.ngram_embedding


def check_ngram_buffers(emb, weights, layer_idx):
    """The head sizes/offsets computed by the module must equal the checkpoint's."""
    for name in ("ngram_heads_vocab_sizes", "ngram_heads_offsets"):
        assert torch.equal(getattr(emb, name), weights[ple_prefix(layer_idx) + name]), name


def ngram_specs_message(error, layer_idx, sequence):
    return ("missing n-gram rows (global): " + ",".join(map(str, error.missing)) + "\n"
            "tools/prepare_layer.py --tokens ... extracts them; by hand:\n  tools/.venv/bin/python -I "
            f"tools/extract.py data/cache/ngram_layer{layer_idx}.{sequence_tag(sequence)}.safetensors \\\n    "
            + " \\\n    ".join(error.specs))


def ngram_specs(config, sequence, layer_idx, cache, known=()):
    """Runs only the official hashing (no weights but the checkpoint's multipliers).

    Returns (rows_per_shard, global rows, extract.py specs) of the rows the sequence needs
    that the files `known` (n-gram files, default none) do not have: empty if there are none.
    """
    config.seed = 0
    real_embedding = torch.nn.Embedding
    torch.nn.Embedding = lambda *a, **k: real_embedding(*a, device="meta", **k)
    ple_index = config.ple_layer_ids.index(layer_idx + 1)
    try:
        emb = ref.Qwen4MoeTextNGramEmbedding(config, config.ple_embed_dim, layer_idx, ple_index)
    finally:
        torch.nn.Embedding = real_embedding
    weights = load_file(cache / f"layer{layer_idx}.safetensors")
    check_ngram_buffers(emb, weights, layer_idx)
    emb.layer_multipliers.copy_(weights[ple_prefix(layer_idx) + "layer_multipliers"])
    total = emb.ngram_embedding.weight.shape[0]
    rows_per_shard = total // config.split_ngram_parts
    emb.ngram_embedding = NGramRows(rows_per_shard, known, layer_idx)
    try:
        emb(torch.tensor([sequence]), None)
    except MissingNGramRows as error:
        return error.rows_per_shard, error.missing, error.specs
    assert emb.ngram_embedding.recorded, "the n-gram lookup was not called"
    return rows_per_shard, [], []


def load_layer_weights(cache, k):
    """CACHE/layer{k}.safetensors: BF16 -> FP32, integer buffers stay I64."""
    path = cache / f"layer{k}.safetensors"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run tools/prepare_layer.py {k}")
    return {n: v.float() if v.is_floating_point() else v for n, v in load_file(path).items()}


class StopAfterRouter(Exception):
    """Raised by the experts pre-hook once the router report has been written."""


def run_layer(config, layer_idx, layer, x, sequence, extracted, ids, report_path=None):
    """Run one layer on x [1, seq, 8192] with the hooks; returns (golden, hooks).

    With report_path: write the router's expert IDs as JSON and raise StopAfterRouter.
    """
    # Intercept the arguments of the delta-rule kernel. forward() looks it up
    # by name in the module, so replacing that module attribute is enough.
    captured = {}
    original = ref.torch_chunk_gated_delta_rule
    linear = layer.layer_type == "linear_attention"

    def spy(query, key, value, g, beta, **kwargs):
        captured.update(query=query, key=key, value=value, g=g, beta=beta)
        result = original(query, key, value, g=g, beta=beta, **kwargs)
        captured["core_attn_out"] = result[0]             # [1, seq, 32, 128]
        return result

    # Forward hooks and a pre-hook capture the values between the sub-modules.
    hooks = {}
    if linear:
        layer.linear_attn.in_proj_z.register_forward_hook(
            lambda module, args, output: hooks.update(z=output))
        layer.linear_attn.register_forward_hook(
            lambda module, args, output: hooks.update(attn_out=output))
    else:
        attention_hooks(layer.self_attn, hooks)
    layer.attn_hyper_connection.register_forward_hook(
        lambda module, args, output: hooks.update(mixed=output[0], inject=output[2]))
    layer.mlp_hyper_connection.register_forward_pre_hook(
        lambda module, args: hooks.update(streams=args[0]))

    layer.mlp_hyper_connection.register_forward_hook(
        lambda module, args, output: hooks.update(moe_input=output[0], moe_inject=output[2]))
    layer.mlp.gate.register_forward_hook(
        lambda module, args, output: hooks.update(
            router_logits=output[0], expert_weights=output[1], expert_ids=output[2]))

    def check_experts(module, args):
        # Runs before the experts compute anything: slices that were not
        # extracted are uninitialized memory, so the outputs would be garbage.
        chosen = set(args[1].flatten().tolist())
        missing = sorted(chosen - extracted)
        if report_path:
            write_router_report(report_path, layer_idx, sequence, hooks, extracted)
            raise StopAfterRouter
        if missing:
            raise SystemExit(f"the router chose experts {missing} that are not extracted "
                             f"(layer {layer_idx}): run tools/prepare_layer.py {layer_idx} --tokens "
                             f"{','.join(map(str, sequence))} to extract them (extracted: {sorted(extracted)})")

    layer.mlp.experts.register_forward_pre_hook(check_experts)
    layer.mlp.experts.register_forward_hook(
        lambda module, args, output: hooks.update(expert_out=output))
    layer.mlp.shared_expert.register_forward_hook(
        lambda module, args, output: hooks.update(shared_expert_out=output))
    # The hook sees the logit of shared_expert_gate; the sigmoid is applied here,
    # exactly as Qwen4MoeTextSparseMoeBlock.forward does (F.sigmoid on that output).
    layer.mlp.shared_expert_gate.register_forward_hook(
        lambda module, args, output: hooks.update(shared_gate=torch.sigmoid(output)))
    layer.mlp.register_forward_hook(
        lambda module, args, output: hooks.update(moe_out=output))
    layer.register_forward_hook(
        lambda module, args, kwargs, output: hooks.update(layer_out=output), with_kwargs=True)

    if layer.ple is not None:
        ple = layer.ple
        ple.ple_embedding.register_forward_hook(
            lambda module, args, output: hooks.update(ple_embedding=output))
        ple.key_proj.register_forward_hook(
            lambda module, args, output: hooks.update(ple_key_proj=output))
        ple.norm_key.register_forward_hook(
            lambda module, args, output: hooks.update(ple_key=output))
        ple.value_proj.register_forward_hook(
            lambda module, args, output: hooks.update(ple_value=output))
        ple.norm_query.register_forward_hook(
            lambda module, args, output: hooks.update(ple_query=output))
        ple.norm_conv.register_forward_hook(
            lambda module, args, output: hooks.update(ple_conv_input=output))
        ple.register_forward_hook(lambda module, args, output: hooks.update(ple_out=output))
        layer.attn_hyper_connection.register_forward_pre_hook(
            lambda module, args: hooks.update(ple_streams=args[0]))

        # The gate sigmoid is a plain torch.sigmoid call inside PLE.forward. Record
        # the output of the first call made while the PLE runs: the reference's own
        # values, no recomputation.
        recording = {"on": False}

        def recording_sigmoid(t, *a, **k):
            out = real_sigmoid(t, *a, **k)
            if recording["on"] and "ple_gate" not in hooks:
                hooks["ple_gate"] = out                    # [1, seq, 4, 1]
            return out

        def ple_start(module, args):
            recording["on"] = True
            torch.sigmoid = recording_sigmoid

        def ple_stop(module, args, output):
            recording["on"] = False
            torch.sigmoid = real_sigmoid

        ple.register_forward_pre_hook(ple_start)
        ple.register_forward_hook(ple_stop)
        # Output of the dilated causal conv + SiLU (the part added to the gated value).
        real_conv = ple._short_conv
        ple._short_conv = lambda *a, **k: hooks.setdefault("ple_conv", real_conv(*a, **k))

    real_sigmoid = torch.sigmoid
    if linear:
        position_embeddings = attention_mask = None
        ref.torch_chunk_gated_delta_rule = spy
    else:
        position_embeddings, attention_mask = full_attention_inputs(config, x[..., :config.hidden_size])
        real_rope, real_eager = ref.apply_rotary_pos_emb, ref.eager_attention_forward
        ref.apply_rotary_pos_emb = spy_rope(real_rope, hooks)
        ref.eager_attention_forward = spy_eager(real_eager, hooks)
    try:
        with torch.no_grad():
            layer(x, position_embeddings=position_embeddings, attention_mask=attention_mask,
                  conv_mask=None, cache=None, ple_input_ids=ids)
    finally:
        # restore even if an error occurs
        ref.torch_chunk_gated_delta_rule = original
        if not linear:
            ref.apply_rotary_pos_emb, ref.eager_attention_forward = real_rope, real_eager
        torch.sigmoid = real_sigmoid
    mixed = hooks["mixed"]
    if not linear:
        return full_attention_golden(layer, sequence, hooks, position_embeddings, attention_mask), hooks
    assert captured, "the intercepted kernel was not called"

    # The normalized heads are computed inside the kernel: use the reference's
    # own l2norm function and the same 1/sqrt(128) scale.
    q, k = captured["query"][0], captured["key"][0]       # [seq, 16, 128]
    # State after each token: run the recurrent form one token at a time,
    # chaining the state. Its outputs must match the chunked kernel's.
    state, recurrent_out, states = None, [], []
    for i in range(q.shape[0]):
        out_i, state = ref.torch_recurrent_gated_delta_rule(
            captured["query"][:, i:i + 1], captured["key"][:, i:i + 1],
            captured["value"][:, i:i + 1], captured["g"][:, i:i + 1],
            captured["beta"][:, i:i + 1], initial_state=state,
            output_final_state=True, use_qk_l2norm_in_kernel=True)
        recurrent_out.append(out_i[0, 0])                  # [32, 128]
        states.append(state[0])                            # [32, 128, 128]
    recurrent_out = torch.stack(recurrent_out)
    chunked_out = captured["core_attn_out"][0]             # [seq, 32, 128]
    print("chunked vs recurrent max abs diff:", (chunked_out - recurrent_out).abs().max().item())
    torch.testing.assert_close(recurrent_out, chunked_out, rtol=1e-4, atol=1e-4)

    golden = {
        "mixed": mixed[0],                                 # [seq, 2048]
        "query": q.flatten(-2),                            # [seq, 2048], after conv+SiLU
        "key": k.flatten(-2),
        "value": captured["value"][0].flatten(-2),         # [seq, 4096]
        "query_heads": ref.l2norm(q) * q.shape[-1] ** -0.5,  # [seq, 16, 128]
        "key_heads": ref.l2norm(k),
        "log_decay": captured["g"][0],                     # [seq, 32]  g in the reference
        "decay": captured["g"][0].exp(),                   # [seq, 32]  state multiplier
        "beta": captured["beta"][0],                       # [seq, 32]
        "core_attn_out": chunked_out,                      # [seq, 32, 128] real forward path
        "state": torch.stack(states),                      # [seq, 32, 128, 128] [head][k][v]
        "z": hooks["z"][0],                                # [seq, 4096] in_proj_z · mixed
        "attn_out": hooks["attn_out"][0],                  # [seq, 2048] out_proj output
        "inject": hooks["inject"][0],                      # [seq, 4] 2·sigmoid weights
        "streams": hooks["streams"][0],                    # [seq, 8192] 4 streams after attention
        "moe_input": hooks["moe_input"][0],                # [seq, 2048] mlp_hyper_connection output
        "moe_inject": hooks["moe_inject"][0],              # [seq, 4]
        "router_logits": hooks["router_logits"],           # [seq, 256]
        "expert_weights": hooks["expert_weights"],         # [seq, 8] top-8 probs, renormalized
        # IDs are saved as float32: exact for integers < 2^24 (here < 256), and
        # it lets the Rust Shard reader and verify.py read every tensor the same way.
        "expert_ids": hooks["expert_ids"],                 # [seq, 8]
        "expert_out": hooks["expert_out"],                 # [seq, 2048] weighted sum of the 8 experts
        "shared_expert_out": hooks["shared_expert_out"],   # [seq, 2048] before its gate
        "shared_gate": hooks["shared_gate"],               # [seq, 1] sigmoid of the gate logit
        "moe_out": hooks["moe_out"][0],                    # [seq, 2048] expert_out + gate * shared
        "layer_out": hooks["layer_out"][0],                # [seq, 8192] the 4 streams after the layer
    }
    golden = {k: v.float().contiguous() for k, v in golden.items()}
    if layer.ple is not None:
        # PLE (layer 1 only). `ple_gate` is the reference's own sigmoid output.
        ple_keys = {
            "ple_embedding": hooks["ple_embedding"][0],    # [seq, 2048] the 16 rows concatenated
            "ple_gate": hooks["ple_gate"][0, :, :, 0],     # [seq, 4] sigmoid(signed sqrt gate) per stream
            "ple_out": hooks["ple_out"][0],                # [seq, 8192] output of the PLE module
            "ple_streams": hooks["ple_streams"][0],        # [seq, 8192] streams after the PLE
            # Debugging intermediates, all straight from module hooks:
            "ple_key_proj": hooks["ple_key_proj"][0],      # [seq, 8192] key_proj output, before norm_key
            "ple_key": hooks["ple_key"][0],                # [seq, 8192] norm_key output
            "ple_value": hooks["ple_value"][0],            # [seq, 2048] value_proj output
            "ple_query": hooks["ple_query"][0],            # [seq, 8192] norm_query(streams in)
            "ple_conv_input": hooks["ple_conv_input"][0],  # [seq, 8192] norm_conv output (conv input)
            "ple_conv": hooks["ple_conv"][0],              # [seq, 8192] conv taps + SiLU
        }
        golden |= {k: v.float().contiguous() for k, v in ple_keys.items()}
        # Row indices exceed 2^24 (up to 1.6e8), so float32 would not be exact: int64.
        rows = layer.ple.ple_embedding.ngram_embedding.recorded[0]
        assert len(layer.ple.ple_embedding.ngram_embedding.recorded) == 1
        golden["ngram_rows"] = rows[0].contiguous()        # [seq, 16] int64 global rows
    return golden, hooks


def full_attention_inputs(config, inputs_embeds):
    """position_embeddings and mask exactly as Qwen4MoeTextModel.forward builds them
    for a forward without cache and padding."""
    batch, seq = inputs_embeds.shape[:2]
    position_ids = torch.arange(seq).view(1, 1, -1).expand(4, batch, -1)[1:]   # [3, 1, seq] T, H, W
    rotary = ref.Qwen4MoeTextRotaryEmbedding(config)
    position_embeddings = rotary(inputs_embeds, position_ids)                  # cos, sin [1, seq, 64]
    mask = create_compression_mask(config=config, inputs_embeds=inputs_embeds,
                                   attention_mask=None, cache=None)            # cumulative counts [1, seq+1]
    return position_embeddings, mask


def attention_hooks(attn, hooks):
    """Hooks on Qwen4MoeTextAttention and its children (all but RoPE and eager attention)."""
    def q_proj(module, args, output):
        query, gate = torch.chunk(output.view(*output.shape[:-1], -1, 2 * attn.head_dim), 2, dim=-1)
        hooks.update(q_proj_query=query, gate=gate.reshape(*output.shape[:-1], -1))
    attn.q_proj.register_forward_hook(q_proj)
    attn.q_norm.register_forward_hook(lambda m, a, output: hooks.update(query=output))
    attn.k_norm.register_forward_hook(lambda m, a, output: hooks.update(key=output))
    attn.v_proj.register_forward_hook(
        lambda m, a, output: hooks.update(value=output.view(*output.shape[:-1], -1, attn.head_dim)))
    attn.o_proj.register_forward_pre_hook(lambda m, args: hooks.update(gated=args[0]))
    attn.indexer.register_forward_hook(lambda m, a, kw, output: hooks.update(indexer_selection=output),
                                       with_kwargs=True)
    attn.register_forward_hook(lambda m, a, output: hooks.update(attn_out=output[0]))


def spy_rope(real, hooks):
    """Records the output of the attention's own RoPE call (q and k given); the
    indexer calls the same function with other shapes."""
    def spy(q, k=None, cos=None, sin=None, unsqueeze_dim=1):
        out = real(q, k, cos, sin, unsqueeze_dim)
        if k is not None and "query_rope" not in hooks:
            hooks.update(query_rope=out[0].transpose(1, 2), key_rope=out[1].transpose(1, 2))
        return out
    return spy


def spy_eager(real, hooks):
    def spy(module, query, key, value, attention_mask, scaling, **kwargs):
        out, weights = real(module, query, key, value, attention_mask, scaling, **kwargs)
        hooks.update(core_attn_out=out, attn_weights=weights, attn_mask=attention_mask)
        return out, weights
    return spy


def full_attention_golden(layer, sequence, hooks, position_embeddings, compression_mask):
    """Golden tensors of a full-attention layer, plus the oracle's own checks."""
    seq = len(sequence)
    selection = hooks["indexer_selection"][0]                  # [seq, budget + 3], -1 = unused slot
    run_full_attention_checks(layer, hooks, position_embeddings, selection)
    golden = {
        "mixed": hooks["mixed"][0],                            # [seq, 2048]
        "q_proj_query": hooks["q_proj_query"][0],              # [seq, 16, 256] first half of each head, before q_norm
        "gate": hooks["gate"][0],                              # [seq, 4096] second halves; sigmoid(gate) multiplies the output
        "query": hooks["query"][0],                            # [seq, 16, 256] after q_norm, before RoPE
        "key": hooks["key"][0],                                # [seq, 2, 256] after k_norm, before RoPE
        "value": hooks["value"][0],                            # [seq, 2, 256]
        "query_rope": hooks["query_rope"][0],                  # [seq, 16, 256] after RoPE
        "key_rope": hooks["key_rope"][0],                      # [seq, 2, 256]
        "attn_weights": hooks["attn_weights"][0],              # [16, seq, seq] softmax probabilities
        "core_attn_out": hooks["core_attn_out"][0].flatten(-2),  # [seq, 4096] before the sigmoid gate
        "gated": hooks["gated"][0],                            # [seq, 4096] input of o_proj
        "attn_out": hooks["attn_out"][0],                      # [seq, 2048] o_proj output
        "inject": hooks["inject"][0],
        "streams": hooks["streams"][0],
        "moe_input": hooks["moe_input"][0],
        "moe_inject": hooks["moe_inject"][0],
        "router_logits": hooks["router_logits"],
        "expert_weights": hooks["expert_weights"],
        # float32 like the other IDs (see run_layer)
        "expert_ids": hooks["expert_ids"],
        "expert_out": hooks["expert_out"],
        "shared_expert_out": hooks["shared_expert_out"],
        "shared_gate": hooks["shared_gate"],
        "moe_out": hooks["moe_out"][0],
        "layer_out": hooks["layer_out"][0],
    }
    golden = {k: v.float().contiguous() for k, v in golden.items()}
    # Positions into the KV sequence, -1 for unused slots: an index list, so int64 like
    # ngram_rows (not float32 like expert_ids, which are tiny and only read by Rust as floats).
    golden["indexer_selection"] = selection.to(torch.int64).contiguous()   # [seq, budget + ratio - 1]
    assert golden["query_rope"].shape == (seq, 16, 256) and golden["attn_weights"].shape == (16, seq, seq)
    return golden


def hand_rope(x, positions, base=1e7, rotary_dim=64):
    """Plain RoPE written by hand, in float64: x [seq, heads, 256]. Pairs (j, j+32) of
    the first 64 dims rotate by pos * base^(-2j/64); the other dims are untouched."""
    half = rotary_dim // 2
    x = x.double()
    theta = positions.double()[:, None] * base ** (-2.0 * torch.arange(half).double() / rotary_dim)
    cos, sin = theta.cos()[:, None, :], theta.sin()[:, None, :]            # [seq, 1, 32]
    a, b = x[..., :half], x[..., half:rotary_dim]
    return torch.cat([a * cos - b * sin, b * cos + a * sin, x[..., rotary_dim:]], dim=-1)


def run_full_attention_checks(layer, hooks, position_embeddings, selection):
    seq = selection.shape[0]
    # 1. The indexer keeps everything: every query i sees exactly the keys 0..i.
    for i in range(seq):
        seen = sorted(set(selection[i].tolist()) - {-1})
        assert seen == list(range(i + 1)), (i, seen)
        assert (selection[i] >= 0).sum().item() == i + 1, "duplicate selections"
    # The mask the attention really used has the same support as the causal one.
    used = hooks["attn_mask"][0, 0] == 0
    assert torch.equal(used, torch.ones(seq, seq, dtype=torch.bool).tril())
    print(f"indexer selection == causal mask: query i sees exactly keys 0..i ({seq} positions, "
          f"budget {layer.self_attn.indexer.token_budget})")
    # 2. Hand-written RoPE against the library output.
    positions = torch.arange(seq)
    diffs = []
    for name, before in (("query_rope", "query"), ("key_rope", "key")):
        mine = hand_rope(hooks[before][0], positions)
        diffs.append((mine - hooks[name][0].double()).abs().max().item())
    print(f"hand-written RoPE vs library: max abs diff query {diffs[0]:.2e} key {diffs[1]:.2e}")
    assert max(diffs) < 1e-5, diffs
    # 3. The sigmoid gate multiplies the attention output before o_proj.
    expected = hooks["core_attn_out"][0].flatten(-2) * torch.sigmoid(hooks["gate"][0])
    assert torch.allclose(expected, hooks["gated"][0], rtol=1e-6, atol=1e-6)
    cos, sin = position_embeddings
    assert cos.shape == (1, seq, 64), cos.shape


def router_margins(hooks):
    """Per token (p8, p9): how robust is the top-8 choice? Margin = p8 - p9."""
    ranked = hooks["router_logits"].softmax(-1).sort(descending=True, dim=-1).values
    return [(ranked[i, 7].item(), ranked[i, 8].item()) for i in range(ranked.shape[0])]


def print_margins(sequence, hooks):
    for i, (token, (p8, p9)) in enumerate(zip(sequence, router_margins(hooks))):
        print(f"token {i} ({token}) experts {hooks['expert_ids'][i].tolist()}  "
              f"p8 {p8:.6f} p9 {p9:.6f} margin {p8 - p9:.3e}")


def write_router_report(path, layer_idx, sequence, hooks, extracted):
    ids = hooks["expert_ids"].tolist()
    chosen = sorted({e for row in ids for e in row})
    report = {
        "layer": layer_idx, "sequence": sequence,
        "expert_ids": chosen,                                # sorted union over the tokens
        "missing": sorted(set(chosen) - extracted),
        "per_token": [{"token": t, "experts": row, "p8": p8, "p9": p9, "margin": p8 - p9}
                      for t, row, (p8, p9) in zip(sequence, ids, router_margins(hooks))],
    }
    Path(path).write_text(json.dumps(report, indent=1))


MIXER = "model.language_model.hyper_connection_mixer."
LM_HEAD = "lm_head.weight"
LM_HEAD_CHUNK = 16384


def load_by_path(name):
    """`python -I` does not put this directory on sys.path: load a sibling script by path."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def decode_token(encoding, token):
    """Text of one token ID; IDs outside the tiktoken vocabulary (special tokens) are shown as such."""
    try:
        return encoding.decode_single_token_bytes(token).decode("utf-8", errors="replace")
    except KeyError:
        return f"<special {token}>"


def run_head(config, streams, sequence, cache, out):
    """Final mixer + lm_head on streams [1, seq, 8192] (the output of the last layer)."""
    import torch.nn.functional as F
    # The streams fed to the mixer must be the golden of layer 39, bit for bit.
    last_golden = ROOT / f"data/golden_sky_layer{config.num_hidden_layers - 1}.safetensors"
    if last_golden.exists() and sequence == [1719, 12515, 369]:
        with safe_open(last_golden, "pt") as f:
            assert torch.equal(streams[0], f.get_tensor("layer_out")), "mixer input != golden layer_out"
        print(f"mixer input equals {last_golden.name} layer_out (torch.equal)")
    for name in ("head", "lm_head"):
        if not (cache / f"{name}.safetensors").exists():
            raise SystemExit(f"{cache / (name + '.safetensors')} is missing: run tools/prepare_head.py")
    weights = {k: v.float() for k, v in load_file(cache / "head.safetensors").items()}
    mixer = ref.Qwen4MoeTextGatedResidual(config, use_combine=False)
    assert mixer.block_inject_weight is None
    mixer = load_module(mixer, weights, MIXER, set())
    with torch.no_grad():
        hidden = mixer(streams)[0]                        # [seq, 2048]
    assert hidden.shape == (len(sequence), config.hidden_size), hidden.shape

    vocab = config.vocab_size
    logits = torch.empty(len(sequence), vocab)
    with safe_open(cache / "lm_head.safetensors", "pt") as f:
        weight = f.get_slice(LM_HEAD)
        assert weight.get_shape() == [vocab, config.hidden_size], weight.get_shape()
        with torch.no_grad():
            for start in range(0, vocab, LM_HEAD_CHUNK):
                stop = min(start + LM_HEAD_CHUNK, vocab)
                rows = weight[start:stop].float()         # BF16 -> FP32 without loss
                logits[:, start:stop] = F.linear(hidden, rows)
                if start == 0:
                    # Justify the chunking: a real nn.Linear on the same rows gives the same bits.
                    linear = torch.nn.Linear(config.hidden_size, stop - start, bias=False)
                    linear.weight.data = rows
                    assert torch.equal(linear(hidden), logits[:, start:stop]), "chunk != nn.Linear"
                    print(f"lm_head chunk of {stop - start} rows equals nn.Linear (torch.equal)")
                del rows
    top_logits, top_ids = logits.topk(10, dim=-1)         # descending
    save_file({"hidden": hidden.contiguous(), "logits": logits, "top_ids": top_ids.contiguous(),
               "top_logits": top_logits.contiguous()}, out,
              metadata={"sequence": json.dumps(sequence), "source": "transformers qwen4_moe, CPU FP32"})
    print("wrote", out.relative_to(ROOT), f"({out.stat().st_size / 2**20:.1f} MB)")

    encoding = load_by_path("tokens").build_encoding()
    probs = logits.softmax(dim=-1)
    for pos, token in enumerate(sequence):
        print(f"position {pos} (input token {token} {decode_token(encoding, token)!r}), top 10:")
        for rank in range(10):
            t = top_ids[pos, rank].item()
            print(f"  {rank + 1:2d}. id {t:6d} {decode_token(encoding, t)!r:18s} "
                  f"logit {top_logits[pos, rank].item():9.4f}  p {probs[pos, t].item():.6f}")
        print(f"  margin top1 - top2: {(top_logits[pos, 0] - top_logits[pos, 1]).item():.4f}")
    next_id = top_ids[-1, 0].item()
    print(f"next token after {sequence}: id {next_id} {decode_token(encoding, next_id)!r}"
          + (f"  (' blue' = 6105: {'yes' if next_id == 6105 else 'NO'})" if sequence == [1719, 12515, 369] else ""))
    print(f"peak RSS: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")


def save_golden(golden, out, sequence):
    save_file(golden, out, metadata={"sequence": json.dumps(sequence),
                                     "source": "transformers qwen4_moe, CPU FP32"})
    for name, value in golden.items():
        print(f"{name:14s} {list(value.shape)}  first: {value.flatten()[:3].tolist()}")
    print("wrote", out.relative_to(ROOT))


def load_config():
    text_config = json.loads((ROOT / "data/config.json").read_text())["text_config"]
    return Qwen4MoeTextConfig(**text_config)


def parse_layer_list(text):
    return [int(x) for x in text.split(",") if x]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokens", default="7,7", help="comma-separated token IDs")
    parser.add_argument("--layers", type=int, default=1,
                        help="run layers 0..N-1 in sequence (layers >= 1 need the cache)")
    parser.add_argument("--cache", default=str(CACHE), help="directory with layer{k}*.safetensors")
    parser.add_argument("--out", default=None,
                        help="golden file name, with {k} for the layer (default: see the docstring)")
    parser.add_argument("--golden-layers", type=parse_layer_list, default=None,
                        help="layers whose golden file is written, e.g. 0,1 (default: the last)")
    parser.add_argument("--report-experts", metavar="FILE", default=None,
                        help="stop after the router of the last layer and write its expert IDs as JSON")
    parser.add_argument("--head", action="store_true",
                        help="after the last layer run the final mixer and lm_head (needs --layers 40)")
    parser.add_argument("--head-out", default="data/golden_sky_head.safetensors",
                        help="golden file of the head (default data/golden_sky_head.safetensors)")
    parser.add_argument("--print-ngram-specs", action="store_true",
                        help="print the extract.py specs of the n-gram rows of the PLE layer and exit")
    args = parser.parse_args()
    sequence = [int(t) for t in args.tokens.split(",")]
    cache = Path(args.cache)
    if not cache.is_absolute():
        cache = Path.cwd() / cache
    torch.manual_seed(0)  # weights not loaded stay random but reproducible
    config = load_config()
    config._attn_implementation = "eager"   # plain matmul/softmax attention
    if args.print_ngram_specs:
        for k in [k for k in range(args.layers) if k + 1 in config.ple_layer_ids]:
            rows_per_shard, _, specs = ngram_specs(config, sequence, k, cache,
                                                   cache_files(cache, f"ngram_layer{k}"))
            print(f"layer {k} shard rows:", rows_per_shard)
            print("\n".join(specs))
        return
    if not 1 <= args.layers <= config.num_hidden_layers:
        raise SystemExit(f"--layers must be in 1..{config.num_hidden_layers}")
    if args.head and args.layers != config.num_hidden_layers:
        raise SystemExit(f"--head needs --layers {config.num_hidden_layers}")
    last = args.layers - 1
    golden_layers = [last] if args.golden_layers is None else args.golden_layers
    assert all(0 <= k <= last for k in golden_layers), f"--golden-layers must be within 0..{last}"
    out_pattern = args.out or ("data/golden_layer{k}.safetensors" if sequence == [7, 7]
                               else "data/golden_sky_layer{k}.safetensors")
    if "{k}" not in out_pattern and len(golden_layers) > 1:
        raise SystemExit("--out needs a {k} to write more than one golden file")
    if args.report_experts and golden_layers != [last]:
        print("note: --report-experts stops after the router; no golden file is written")

    x = torch.stack([embedding_row(t, cache) for t in sequence])[None]  # [batch=1, seq, 2048]
    streams = x.repeat(1, 1, config.hc_count)             # as in Qwen4MoeTextModel: 4 equal streams
    ids = torch.tensor([sequence])                        # [batch, seq] int64, as Qwen4MoeTextModel passes
    for k in range(args.layers):
        is_last = k == last
        report = args.report_experts if is_last else None
        if k == 0:
            # The whole layer 0 is the real Qwen4MoeTextDecoderLayer, with the full
            # config: 256 experts. Their tensors come from torch.empty (not touched).
            weights = load_weights()
            config._experts_implementation = "eager"
            layer = ref.Qwen4MoeTextDecoderLayer(config, layer_idx=0)
            assert layer.mlp.experts.config._experts_implementation == "eager"
            prefix = layer_prefix(0)
            layer = load_module(layer, weights, prefix, {n[len(prefix):] for n in EXPERT_TENSORS})
            extracted = load_experts(layer, expert_files(0, cache))
            layer_ids = None
        else:
            prefix = layer_prefix(k)
            weights = load_layer_weights(cache, k)
            layer = build_layer(config, k)
            table = None
            if layer.ple is not None:
                table = attach_ngram_rows(layer, config, k, cache)
                check_ngram_buffers(layer.ple.ple_embedding, weights, k)
            experts = {prefix + "mlp.experts." + n for n in ("gate_up_proj", "down_proj")}
            layer = load_module(layer, weights, prefix, {n[len(prefix):] for n in experts})
            if layer.ple is not None:
                # `layer_multipliers` comes from the checkpoint (config seed is null).
                assert torch.equal(layer.ple.ple_embedding.layer_multipliers,
                                   weights[ple_prefix(k) + "layer_multipliers"])
            experts_paths = expert_files(k, cache)
            if experts_paths:
                extracted = load_experts(layer, experts_paths, sorted(experts))
            elif report:
                extracted = set()                         # only the router runs
            else:
                raise SystemExit(f"{cache / f'experts_layer{k}.safetensors'} is missing: run tools/prepare_layer.py {k}")
            layer_ids = ids
        try:
            golden, hooks = run_layer(config, k, layer, streams, sequence, extracted, layer_ids, report)
        except StopAfterRouter:
            print(f"wrote {report} (router of layer {k})")
            return
        except MissingNGramRows as error:
            raise SystemExit(ngram_specs_message(error, k, sequence))
        print(f"layer {k}:")
        print_margins(sequence, hooks)
        if k in golden_layers:
            out = ROOT / out_pattern.format(k=k)
            save_golden(golden, out, sequence)
        if k > 0 and layer.ple is not None:
            rows = golden["ngram_rows"]
            shard = table.rows_per_shard
            print("n-gram rows per shard:", shard, " distinct rows:", len(set(rows.flatten().tolist())))
            for i, token in enumerate(sequence):
                print(f"token {i} ({token}) rows (shard:local):",
                      " ".join(f"{r // shard}:{r % shard}" for r in rows[i].tolist()))
        streams = hooks["layer_out"].detach().clone()     # [1, seq, 8192]
        del layer, hooks, golden, weights
        gc.collect()
    if args.head:
        run_head(config, streams, sequence, cache, ROOT / args.head_out)


if __name__ == "__main__":
    main()
