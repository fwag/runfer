"""Build a fake checkpoint from the local extracts, to test the checkpoint path.

Usage:
    tools/.venv/bin/python tools/make_test_shards.py DIRECTORY
    cargo run --release -- --tokens=1719,12515,369 DIRECTORY

Tensors are spread over the same files as in the official index
(model-000NN-of-00033.safetensors) and a model.safetensors.index.json is
written. The embedding table has max(ID)+1 rows: only the rows of
data/embedding.safetensors (7, 1719, 12515, 369) are real, the others are
zero. The output must match the one computed from the extracts.
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, safe_open, save_file

ROOT = Path(__file__).resolve().parent.parent
P = "model.language_model.layers.0."
EMBED = "model.language_model.embed_tokens.weight"
SHARDS = {
    11: [P + "attn_hyper_connection.hc_norm.weight",
         P + "mlp_hyper_connection.input_mix_weight_down.weight"],
    31: [P + "linear_attn.conv1d.weight",
         P + "mlp_hyper_connection.hc_norm.weight",
         P + "mlp_hyper_connection.input_mix_weight_up.weight"],
    32: [EMBED, P + "attn_hyper_connection.input_mix_weight_down.weight",
         P + "linear_attn.in_proj_qkv.weight", P + "linear_attn.in_proj_a.weight",
         P + "linear_attn.in_proj_b.weight"],
    33: [P + "attn_hyper_connection.input_mix_weight_up.weight",
         P + "linear_attn.A_log", P + "linear_attn.dt_bias",
         P + "linear_attn.in_proj_z.weight", P + "linear_attn.norm.weight",
         P + "linear_attn.out_proj.weight",
         P + "attn_hyper_connection.block_inject_weight.weight",
         P + "mlp_hyper_connection.block_inject_weight.weight",
         P + "mlp.gate.weight"],
}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    weights = {}
    for name in ("layer0", "qkv", "gates", "attn_out", "moe_router"):
        weights |= load_file(ROOT / f"data/{name}.safetensors")
    # Real rows: the IDs listed in the rows: metadata of the embedding extract.
    path = ROOT / "data/embedding.safetensors"
    rows = load_file(path)[EMBED]
    with safe_open(path, "pt") as f:
        ids = json.loads(f.metadata()["rows:" + EMBED])
    embedding = torch.zeros(max(ids) + 1, 2048, dtype=torch.bfloat16)
    for row, token in enumerate(ids):
        embedding[token] = rows[row]
    weights[EMBED] = embedding

    weight_map = {}
    for number, names in SHARDS.items():
        filename = f"model-{number:05}-of-00033.safetensors"
        save_file({n: weights[n].contiguous() for n in names}, out / filename)
        weight_map |= {n: filename for n in names}
    index = {"metadata": {"note": "fake test checkpoint"}, "weight_map": weight_map}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
