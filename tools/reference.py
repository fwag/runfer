"""Oracolo: attivazioni del layer 0 calcolate dal codice ufficiale di transformers.

Uso (venv creato da tools/requirements.txt):
    tools/.venv/bin/python tools/reference.py   # scrive data/golden_layer0.safetensors

Il punto è NON reimplementare la matematica. Si istanziano i moduli veri del
layer 0 (Qwen4MoeTextGatedResidual e Qwen4MoeTextGatedDeltaNet), si caricano
solo i pesi estratti e si intercettano gli argomenti che il layer passa al
kernel della regola delta. Quei valori sono per definizione quelli del
riferimento, qualunque cosa ci sia scritta dentro.

Sequenza: [7, 7], le due posizioni della modalità --two-tokens.
"""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers.models.qwen4_moe import modeling_qwen4_moe as ref
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

ROOT = Path(__file__).resolve().parent.parent
LAYER = "model.language_model.layers.0."
SEQUENCE = [7, 7]


def load_weights():
    """Unisce gli estratti locali; i valori BF16 diventano FP32 senza perdita."""
    weights = {}
    for name in ("layer0", "qkv", "gates"):
        weights |= load_file(ROOT / f"data/{name}.safetensors")
    return {k: v.float() for k, v in weights.items()}


def load_module(module, weights, prefix, allowed_missing):
    """Carica i pesi con quel prefisso e controlla quali restano casuali."""
    state = {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
    result = module.load_state_dict(state, strict=False)
    assert not result.unexpected_keys, result.unexpected_keys
    # I pesi mancanti restano all'inizializzazione casuale: va bene solo se
    # vengono usati DOPO i punti che salviamo.
    assert set(result.missing_keys) == set(allowed_missing), result.missing_keys
    return module.eval()


def main():
    torch.manual_seed(0)  # i pesi non caricati restano casuali ma riproducibili
    config = Qwen4MoeTextConfig(**json.loads((ROOT / "data/config.json").read_text())["text_config"])
    weights = load_weights()

    # block_inject_weight serve solo per reiniettare l'uscita: non ci interessa.
    gate = load_module(ref.Qwen4MoeTextGatedResidual(config), weights,
                       LAYER + "attn_hyper_connection.", ["block_inject_weight.weight"])
    # in_proj_z, norm e out_proj agiscono dopo la regola delta: non ci interessano.
    attn = load_module(ref.Qwen4MoeTextGatedDeltaNet(config, layer_idx=0), weights,
                       LAYER + "linear_attn.", ["in_proj_z.weight", "norm.weight", "out_proj.weight"])

    # L'estratto contiene solo la riga dell'ID 7: la sequenza [7, 7] la ripete.
    assert set(SEQUENCE) == {7}
    embedding = weights["embedding_id_7"][0]
    x = embedding.expand(1, len(SEQUENCE), -1)            # [batch=1, seq=2, 2048]
    hyper = x.repeat(1, 1, config.hc_count)               # come Qwen4MoeTextModel: 4 stream uguali

    # Intercetta gli argomenti del kernel della regola delta. forward() lo cerca
    # per nome nel modulo, quindi basta sostituire il nome nel modulo.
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
        ref.torch_chunk_gated_delta_rule = original  # ripristina anche in caso di errore
    assert captured, "il kernel intercettato non è stato chiamato"

    # Le teste normalizzate si calcolano dentro il kernel: usiamo la stessa
    # funzione l2norm del riferimento e la stessa scala 1/sqrt(128).
    q, k = captured["query"][0], captured["key"][0]       # [seq, 16, 128]
    golden = {
        "mixed": mixed[0],                                 # [seq, 2048]
        "query": q.flatten(-2),                            # [seq, 2048], dopo conv+SiLU
        "key": k.flatten(-2),
        "value": captured["value"][0].flatten(-2),         # [seq, 4096]
        "query_heads": ref.l2norm(q) * q.shape[-1] ** -0.5,  # [seq, 16, 128]
        "key_heads": ref.l2norm(k),
        "log_decay": captured["g"][0],                     # [seq, 32]  g del riferimento
        "decay": captured["g"][0].exp(),                   # [seq, 32]  moltiplicatore dello stato
        "beta": captured["beta"][0],                       # [seq, 32]
    }
    golden = {k: v.float().contiguous() for k, v in golden.items()}
    out = ROOT / "data/golden_layer0.safetensors"
    save_file(golden, out, metadata={"sequence": json.dumps(SEQUENCE),
                                     "source": "transformers qwen4_moe, CPU FP32"})
    for name, value in golden.items():
        print(f"{name:12s} {list(value.shape)}  primi: {value.flatten()[:3].tolist()}")
    print("scritto", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
