"""Build a fake checkpoint from the local extracts, to test the checkpoint path.

Usage:
    tools/.venv/bin/python tools/make_test_shards.py DIRECTORY
    cargo run --release -- --gates DIRECTORY 7

Tensors are spread over the same files as in the official index
(model-000NN-of-00033.safetensors) and a model.safetensors.index.json is
written. The embedding table has 8 rows: only row 7 is real, the others are
zero. The output must match the one computed from the extracts.
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent.parent
P = "model.language_model.layers.0."
EMBED = "model.language_model.embed_tokens.weight"
SHARDS = {
    11: [P + "attn_hyper_connection.hc_norm.weight"],
    31: [P + "linear_attn.conv1d.weight"],
    32: [EMBED, P + "attn_hyper_connection.input_mix_weight_down.weight",
         P + "linear_attn.in_proj_qkv.weight", P + "linear_attn.in_proj_a.weight",
         P + "linear_attn.in_proj_b.weight"],
    33: [P + "attn_hyper_connection.input_mix_weight_up.weight",
         P + "linear_attn.A_log", P + "linear_attn.dt_bias"],
}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    weights = {}
    for name in ("layer0", "qkv", "gates"):
        weights |= load_file(ROOT / f"data/{name}.safetensors")
    embedding = torch.zeros(8, 2048, dtype=torch.bfloat16)
    embedding[7] = weights.pop("embedding_id_7")[0]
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
