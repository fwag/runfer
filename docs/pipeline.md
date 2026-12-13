# Pipeline del layer 0

Diagrammi in Mermaid: si vedono renderizzati su GitHub/GitLab, in VS Code
(estensione "Markdown Preview Mermaid Support") o su https://mermaid.live.

## Flusso dei dati per un token

Rettangoli: funzioni Rust (`src/layer0.rs`, `src/ops.rs`). Etichette sulle
frecce: shape dei vettori. In tratteggio le parti delle prossime tappe (qui: gli esperti del blocco MoE).

```mermaid
flowchart TD
    tok([token id]) --> emb["WeightSource::embedding"]
    emb -->|"x [2048]"| ini["initial_streams<br/>(x ripetuto 4 volte)"]
    ini -->|"streams [8192]"| fg["hyper_mix<br/>(HyperConnWeights)"]
    fg -->|"mixed [2048]"| pqkv["project(in_proj_qkv)"]
    fg -->|"mixed [2048]"| dg["delta_gates<br/>(GateWeights)"]
    fg -->|"mixed [2048]"| pz["project(in_proj_z)<br/>(OutputWeights)"]

    pqkv -->|"raw [8192]"| conv["conv_step<br/>(conv, history)"]
    hist[("history<br/>3 × raw [8192]")] <-.-> conv
    conv -->|"activated [8192]"| split{"split<br/>2048 | 2048 | 4096"}
    split -->|"Q [2048]"| nq["normalized_heads<br/>scala 1/√128"]
    split -->|"K [2048]"| nk["normalized_heads<br/>scala 1"]
    split -->|"V [4096]"| cv["chunks 128"]
    nq -->|"Q [16, 128]"| rule
    nk -->|"K [16, 128]"| rule
    cv -->|"V [32, 128]"| rule

    dg --> pa["project(in_proj_a) → a [32]<br/>-exp(A_log)·softplus(a + dt_bias)"]
    dg --> pb["project(in_proj_b) → b [32]<br/>sigmoid(b)"]
    pa -->|"log_decay [32] → exp → decay [32]"| rule
    pb -->|"beta [32]"| rule

    rule["delta_rule_step<br/>(per testa V)"] -->|"core_attn_out [32, 128]"| gn["gated_rms_norm<br/>per testa, weight · norm · sigmoid(z)"]
    mem[("memoria S<br/>[32, 128, 128]")] <--> rule
    pz -->|"z [4096] = 32 × 128"| gn
    gn -->|"gated [4096]"| op["project(out_proj)"]
    op -->|"attn_out [2048]"| re["reinject<br/>stream[s] + inject[s] · attn_out"]
    fg -->|"normalized [8192]"| iw["injection_weights<br/>2 · sigmoid(block_inject · normalized / 4)"]
    iw -->|"inject [4]"| re
    ini -->|"streams [8192]"| re
    re -->|"streams [8192]"| fg2["hyper_mix<br/>(mlp_hyper)"]
    fg2 -->|"moe_input [2048]"| rp["project(mlp.gate)"]
    rp -->|"router_logits [256]"| rt["route<br/>softmax, top-8, rinormalizza"]
    rt -->|"expert_ids [8], expert_weights [8]"| moe([esperti del MoE, tappa 4b])
    fg2 -->|"normalized [8192]"| iw2["injection_weights<br/>(mlp_hyper)"]
    iw2 -->|"moe_inject [4]"| out2([reiniezione dell'uscita MoE, tappa 4b])
    moe:::future
    out2:::future
    classDef future stroke-dasharray: 5 5
```

## Moduli e dipendenze

```mermaid
flowchart LR
    main["main.rs<br/>CLI e output JSON"] --> layer0
    main --> weights
    layer0["layer0.rs<br/>pesi per ramo + calcolo"] --> ops["ops.rs<br/>project, sigmoid, softmax, softplus"]
    layer0 --> weights["weights.rs<br/>WeightSource"]
    weights --> st["safetensors.rs<br/>Shard, Tensor"]
    weights -.->|"Extracts"| data[("data/*.safetensors")]
    weights -.->|"Checkpoint"| idx[("model.safetensors.index.json<br/>+ shard")]
```
