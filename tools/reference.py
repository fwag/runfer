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
"""
import argparse
import copy
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers.models.qwen4_moe import modeling_qwen4_moe as ref
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

ROOT = Path(__file__).resolve().parent.parent
LAYER = "model.language_model.layers.0."
EMBEDDING = "model.language_model.embed_tokens.weight"


def embedding_row(token):
    """Embedding of one token ID, from data/embedding.safetensors."""
    with safe_open(ROOT / "data/embedding.safetensors", "pt") as f:
        ids = json.loads(f.metadata()["rows:" + EMBEDDING])
        if token not in ids:
            raise SystemExit(f"token {token} not available: {ids} are the only extracted IDs "
                             "(see tools/extract.py NAME=I,J,K)")
        return f.get_tensor(EMBEDDING)[ids.index(token)].float()


def load_weights():
    """Merge the local extracts; BF16 values become FP32 without loss."""
    weights = {}
    for name in ("layer0", "qkv", "gates", "attn_out"):
        weights |= load_file(ROOT / f"data/{name}.safetensors")
    return {k: v.float() for k, v in weights.items()}


def load_module(module, weights, prefix, allowed_missing_prefixes):
    """Load the weights with that prefix and check which ones stay random."""
    state = {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
    result = module.load_state_dict(state, strict=False)
    assert not result.unexpected_keys, result.unexpected_keys
    # Missing weights keep their random initialization: that is fine only if
    # they are used AFTER the points we save.
    # Allowed by name prefix: a whole sub-module (e.g. the MoE) may stay random.
    stray = [k for k in result.missing_keys if not k.startswith(allowed_missing_prefixes)]
    assert not stray, stray
    return module.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokens", default="7,7", help="comma-separated token IDs")
    parser.add_argument("--out", default="data/golden_layer0.safetensors")
    args = parser.parse_args()
    sequence = [int(t) for t in args.tokens.split(",")]
    torch.manual_seed(0)  # weights not loaded stay random but reproducible
    config = Qwen4MoeTextConfig(**json.loads((ROOT / "data/config.json").read_text())["text_config"])
    weights = load_weights()

    # The whole layer 0 is the real Qwen4MoeTextDecoderLayer. Its MoE block
    # runs after every point we save, so its (random) weights cannot change
    # any saved value. We shrink it to 8 experts only to keep it small:
    # 256 random experts would need several GB.
    small = copy.deepcopy(config)
    small.num_experts = 8
    layer = load_module(ref.Qwen4MoeTextDecoderLayer(small, layer_idx=0), weights, LAYER,
                        ("mlp.", "mlp_hyper_connection."))

    x = torch.stack([embedding_row(t) for t in sequence])[None]  # [batch=1, seq, 2048]
    hyper = x.repeat(1, 1, config.hc_count)               # as in Qwen4MoeTextModel: 4 equal streams

    # Intercept the arguments of the delta-rule kernel. forward() looks it up
    # by name in the module, so replacing that module attribute is enough.
    captured = {}
    original = ref.torch_chunk_gated_delta_rule

    def spy(query, key, value, g, beta, **kwargs):
        captured.update(query=query, key=key, value=value, g=g, beta=beta)
        result = original(query, key, value, g=g, beta=beta, **kwargs)
        captured["core_attn_out"] = result[0]             # [1, seq, 32, 128]
        return result

    # Forward hooks and a pre-hook capture the values between the sub-modules.
    hooks = {}
    layer.linear_attn.in_proj_z.register_forward_hook(
        lambda module, args, output: hooks.update(z=output))
    layer.linear_attn.register_forward_hook(
        lambda module, args, output: hooks.update(attn_out=output))
    layer.attn_hyper_connection.register_forward_hook(
        lambda module, args, output: hooks.update(mixed=output[0], inject=output[2]))
    layer.mlp_hyper_connection.register_forward_pre_hook(
        lambda module, args: hooks.update(streams=args[0]))

    ref.torch_chunk_gated_delta_rule = spy
    try:
        with torch.no_grad():
            # The MoE part runs on random weights; its output is not used.
            layer(hyper, position_embeddings=None, attention_mask=None, conv_mask=None,
                  cache=None, ple_input_ids=None)
    finally:
        ref.torch_chunk_gated_delta_rule = original  # restore even if an error occurs
    assert captured, "the intercepted kernel was not called"
    mixed = hooks["mixed"]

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
    }
    golden = {k: v.float().contiguous() for k, v in golden.items()}
    out = ROOT / args.out
    save_file(golden, out, metadata={"sequence": json.dumps(sequence),
                                     "source": "transformers qwen4_moe, CPU FP32"})
    for name, value in golden.items():
        print(f"{name:12s} {list(value.shape)}  first: {value.flatten()[:3].tolist()}")
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
