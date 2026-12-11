"""Crea un finto checkpoint con gli estratti locali, per provare il ramo "shard".

Uso:
    tools/.venv/bin/python tools/make_test_shards.py DIRECTORY
    cargo run --release -- --gates DIRECTORY 7

I tensori vengono distribuiti negli stessi file dell'indice ufficiale
(model-000NN-of-00033.safetensors) e viene scritto un
model.safetensors.index.json. La tabella degli embedding ha 8 righe: solo la
riga 7 è vera, le altre sono zero. L'output deve coincidere con gli estratti.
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
    index = {"metadata": {"note": "finto checkpoint di test"}, "weight_map": weight_map}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    print("scritto", out)


if __name__ == "__main__":
    main()
