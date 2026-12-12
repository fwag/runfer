# Pipeline del layer 0

Diagrammi in Mermaid: si vedono renderizzati su GitHub/GitLab, in VS Code
(estensione "Markdown Preview Mermaid Support") o su https://mermaid.live.

## Flusso dei dati per un token

Rettangoli: funzioni Rust (`src/layer0.rs`, `src/ops.rs`). Etichette sulle
frecce: shape dei vettori. In tratteggio le parti delle prossime tappe.

```mermaid
flowchart TD
    tok([token id]) --> emb["WeightSource::embedding"]
    emb -->|"x [2048]"| fg["hyper_mix<br/>(HyperConnWeights)"]
    fg -->|"mixed [2048]"| pqkv["project(in_proj_qkv)"]
    fg -->|"mixed [2048]"| dg["delta_gates<br/>(GateWeights)"]
    fg -.->|"mixed [2048]"| pz["project(in_proj_z)<br/>tappa 3"]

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

    rule["delta_rule_step<br/>(per testa V)"] -->|"core_attn_out [32, 128]"| out([uscita della regola delta])
    mem[("memoria S<br/>[32, 128, 128]")] <--> rule
    pz:::future
    classDef future stroke-dasharray: 5 5
```

## Moduli e dipendenze

```mermaid
flowchart LR
    main["main.rs<br/>CLI e output JSON"] --> layer0
    main --> weights
    layer0["layer0.rs<br/>pesi per ramo + calcolo"] --> ops["ops.rs<br/>project, sigmoid, softplus"]
    layer0 --> weights["weights.rs<br/>WeightSource"]
    weights --> st["safetensors.rs<br/>Shard, Tensor"]
    weights -.->|"Extracts"| data[("data/*.safetensors")]
    weights -.->|"Checkpoint"| idx[("model.safetensors.index.json<br/>+ shard")]
```
