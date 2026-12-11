"""Oracle: layer 0 activations computed by the official transformers code.

Usage (venv created from tools/requirements.txt):
    tools/.venv/bin/python -I tools/reference.py   # [7, 7] -> data/golden_layer0.safetensors
    tools/.venv/bin/python -I tools/reference.py --tokens 1719,12515,369 \
        --out data/golden_sky_layer0.safetensors

The point is NOT to reimplement the math. We instantiate the real layer 0
modules (Qwen4MoeTextGatedResidual and Qwen4MoeTextGatedDeltaNet), load only
the extracted weights and intercept the arguments the layer passes to the
delta-rule kernel. Those values are by definition the reference ones,
whatever the code computing them says.

Default sequence: [7, 7], checked by verify.py against `--tokens=7,7`.
Embedding rows: token 7 comes from data/layer0.safetensors, the other tokens
from data/sky.safetensors (rows selected with tools/extract.py NAME=I,J,K).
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


def embedding_row(token, weights):
    """Embedding of one token ID, from whichever local extract contains it."""
    if token == 7:
        return weights["embedding_id_7"][0]
    path = ROOT / "data/sky.safetensors"
    with safe_open(path, "pt") as f:
        ids = json.loads(f.metadata()["rows:" + EMBEDDING])
        if token not in ids:
            raise SystemExit(f"token {token} not available: 7 and {ids} are the only extracted IDs "
                             "(see tools/extract.py NAME=I,J,K)")
        return f.get_tensor(EMBEDDING)[ids.index(token)].float()


def load_weights():
    """Merge the local extracts; BF16 values become FP32 without loss."""
    weights = {}
    for name in ("layer0", "qkv", "gates"):
        weights |= load_file(ROOT / f"data/{name}.safetensors")
    return {k: v.float() for k, v in weights.items()}


def load_module(module, weights, prefix, allowed_missing):
    """Load the weights with that prefix and check which ones stay random."""
    state = {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
    result = module.load_state_dict(state, strict=False)
    assert not result.unexpected_keys, result.unexpected_keys
    # Missing weights keep their random initialization: that is fine only if
    # they are used AFTER the points we save.
    assert set(result.missing_keys) == set(allowed_missing), result.missing_keys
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

    # block_inject_weight only re-injects the output: not needed here.
    gate = load_module(ref.Qwen4MoeTextGatedResidual(config), weights,
                       LAYER + "attn_hyper_connection.", ["block_inject_weight.weight"])
    # in_proj_z, norm and out_proj act after the delta rule: not needed here.
    attn = load_module(ref.Qwen4MoeTextGatedDeltaNet(config, layer_idx=0), weights,
                       LAYER + "linear_attn.", ["in_proj_z.weight", "norm.weight", "out_proj.weight"])

    x = torch.stack([embedding_row(t, weights) for t in sequence])[None]  # [batch=1, seq, 2048]
    hyper = x.repeat(1, 1, config.hc_count)               # as in Qwen4MoeTextModel: 4 equal streams

    # Intercept the arguments of the delta-rule kernel. forward() looks it up
    # by name in the module, so replacing that module attribute is enough.
    captured = {}
    original = ref.torch_chunk_gated_delta_rule

    def spy(query, key, value, g, beta, **kwargs):
        captured.update(query=query, key=key, value=value, g=g, beta=beta)
        return original(query, key, value, g=g, beta=beta, **kwargs)

    ref.torch_chunk_gated_delta_rule = spy
    try:
        with torch.no_grad():
            mixed, _, _ = gate(hyper)
            attn(mixed, cache=None)
    finally:
        ref.torch_chunk_gated_delta_rule = original  # restore even if an error occurs
    assert captured, "the intercepted kernel was not called"

    # The normalized heads are computed inside the kernel: use the reference's
    # own l2norm function and the same 1/sqrt(128) scale.
    q, k = captured["query"][0], captured["key"][0]       # [seq, 16, 128]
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
