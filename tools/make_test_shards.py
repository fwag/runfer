"""Build a fake checkpoint from the local extracts, to test the checkpoint path.

Usage:
    tools/.venv/bin/python tools/make_test_shards.py target/fake_ckpt
    cargo run --release -- --tokens=1719,12515,369 target/fake_ckpt

Tensors are spread over the same files as in the official index
(model-000NN-of-00033.safetensors) and a model.safetensors.index.json is
written. The embedding table has max(ID)+1 rows: only the rows of
data/embedding.safetensors (7, 1719, 12515, 369) are real, the others are
zero. The two expert tensors have all 256 slices (1.5 GB in BF16): zeros,
except the extracted experts (data/moe_experts.safetensors) at their original
index. Use a directory on disk (target/ is gitignored), not a RAM-backed /tmp.
The output must match the one computed from the extracts.

Layer 0 only. Layer 1 is not built here: its n-gram table (128 shard tensors
of 1 250 028 x 128, 41 GB in BF16) would not fit, so the Checkpoint path of
the PLE (shard tensor names, global row -> shard and local row) is covered by
the unit test of the mapping in src/ple.rs, not end to end.
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, safe_open, save_file

ROOT = Path(__file__).resolve().parent.parent
P = "model.language_model.layers.0."
EMBED = "model.language_model.embed_tokens.weight"
EXPERTS = [P + "mlp.experts.gate_up_proj", P + "mlp.experts.down_proj"]
SHARDS = {
    11: [P + "attn_hyper_connection.hc_norm.weight",
         P + "mlp_hyper_connection.input_mix_weight_down.weight",
         EXPERTS[0]],
    12: [EXPERTS[1]],
    31: [P + "linear_attn.conv1d.weight",
         P + "mlp_hyper_connection.hc_norm.weight",
         P + "mlp_hyper_connection.input_mix_weight_up.weight"],
    32: [EMBED, P + "attn_hyper_connection.input_mix_weight_down.weight",
         P + "linear_attn.in_proj_qkv.weight", P + "linear_attn.in_proj_a.weight",
         P + "linear_attn.in_proj_b.weight",
         P + "mlp.shared_expert.gate_proj.weight", P + "mlp.shared_expert.up_proj.weight",
         P + "mlp.shared_expert.down_proj.weight", P + "mlp.shared_expert_gate.weight"],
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
    for name in ("layer0", "qkv", "gates", "attn_out", "moe_router", "moe_experts"):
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
    with safe_open(ROOT / "data/moe_experts.safetensors", "pt") as f:
        expert_ids = {n: json.loads(f.metadata()["rows:" + n]) for n in EXPERTS}

    weight_map = {}
    for number, names in SHARDS.items():
        filename = f"model-{number:05}-of-00033.safetensors"
        tensors = {}
        for n in names:
            if n in EXPERTS:
                # 256 slices, zeros except the extracted ones. Built only now,
                # one at a time, to keep the peak memory low.
                small = weights[n]
                full = torch.zeros(256, *small.shape[1:], dtype=small.dtype)
                for row, expert in enumerate(expert_ids[n]):
                    full[expert] = small[row]
                tensors[n] = full
            else:
                tensors[n] = weights[n].contiguous()
        save_file(tensors, out / filename)
        del tensors
        weight_map |= {n: filename for n in names}
    index = {"metadata": {"note": "fake test checkpoint"}, "weight_map": weight_map}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
