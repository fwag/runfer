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

Experts implementation: config._experts_implementation is None for a module used
outside PreTrainedModel, so @use_experts_implementation falls back to the plain
eager loop in Qwen4MoeTextExperts.forward (the code that is read in the class).
It is set to "eager" explicitly below, and the oracle asserts it.
"""
import argparse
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
EXPERT_TENSORS = (LAYER + "mlp.experts.gate_up_proj", LAYER + "mlp.experts.down_proj")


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
    for name in ("layer0", "qkv", "gates", "attn_out", "moe_router"):
        weights |= load_file(ROOT / f"data/{name}.safetensors")
    # The shared expert and its gate (the 3D routed experts are loaded by load_experts).
    shared = load_file(ROOT / "data/moe_experts.safetensors")
    weights |= {k: v for k, v in shared.items() if k not in EXPERT_TENSORS}
    return {k: v.float() for k, v in weights.items()}


def load_experts(layer):
    """Copy the extracted experts into their original indices of the 256-expert tensors.

    Returns the set of extracted expert IDs. The other slices stay uninitialized
    (never touched): the caller must check that the router only picks extracted ones.
    """
    path = ROOT / "data/moe_experts.safetensors"
    available = None
    with safe_open(path, "pt") as f:
        for name in EXPERT_TENSORS:
            ids = json.loads(f.metadata()["rows:" + name])
            assert available is None or available == ids, "gate_up_proj and down_proj rows differ"
            available = ids
            param = getattr(layer.mlp.experts, name.rsplit(".", 1)[1])
            slices = f.get_tensor(name)                    # [k, ...] BF16
            assert slices.shape[1:] == param.shape[1:], (name, slices.shape, param.shape)
            for row, expert in enumerate(ids):
                param.data[expert] = slices[row].float()   # BF16 -> FP32 without loss
    return set(available)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokens", default="7,7", help="comma-separated token IDs")
    parser.add_argument("--out", default="data/golden_layer0.safetensors")
    args = parser.parse_args()
    sequence = [int(t) for t in args.tokens.split(",")]
    torch.manual_seed(0)  # weights not loaded stay random but reproducible
    config = Qwen4MoeTextConfig(**json.loads((ROOT / "data/config.json").read_text())["text_config"])
    weights = load_weights()

    # The whole layer 0 is the real Qwen4MoeTextDecoderLayer, with the full
    # config: 256 experts. Their tensors come from torch.empty (not touched).
    config._experts_implementation = "eager"
    layer = ref.Qwen4MoeTextDecoderLayer(config, layer_idx=0)
    assert layer.mlp.experts.config._experts_implementation == "eager"
    layer = load_module(layer, weights, LAYER, {n[len(LAYER):] for n in EXPERT_TENSORS})
    extracted = load_experts(layer)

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
        if missing:
            raise SystemExit(f"the router chose experts {missing} that are not in "
                             "data/moe_experts.safetensors: re-run tools/extract.py with these IDs "
                             f"(extracted: {sorted(extracted)})")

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

    ref.torch_chunk_gated_delta_rule = spy
    try:
        with torch.no_grad():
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
    out = ROOT / args.out
    save_file(golden, out, metadata={"sequence": json.dumps(sequence),
                                     "source": "transformers qwen4_moe, CPU FP32"})
    for name, value in golden.items():
        print(f"{name:12s} {list(value.shape)}  first: {value.flatten()[:3].tolist()}")
    # How robust is the top-8 choice? Margin between the 8th and 9th probability.
    probs = hooks["router_logits"].softmax(-1)
    ranked = probs.sort(descending=True, dim=-1).values
    for i, token in enumerate(sequence):
        margin = (ranked[i, 7] - ranked[i, 8]).item()
        print(f"token {i} ({token}) experts {hooks['expert_ids'][i].tolist()}  "
              f"p8 {ranked[i, 7].item():.6f} p9 {ranked[i, 8].item():.6f} margin {margin:.3e}")
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
