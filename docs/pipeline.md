# Pipeline dei layer 0 e 1

Diagrammi in Mermaid: si vedono renderizzati su GitHub/GitLab, in VS Code
(estensione "Markdown Preview Mermaid Support") o su https://mermaid.live.

Convenzioni: rettangoli = funzioni Rust (`src/hyper_connection.rs`, `src/linear_attention.rs`, `src/moe.rs`, `src/ple.rs`, `src/layer.rs`, `src/ops.rs`);
etichette sulle frecce = shape dei vettori; in tratteggio le parti non
ancora implementate.

## Vista d'insieme di un layer

Ogni layer ha la stessa struttura: due blocchi (attenzione e MoE), ciascuno
racchiuso da una hyper connection che legge i quattro stream e poi vi
reinietta l'uscita. Nei layer di tipo full_attention (3, 7, …, 39) cambia
solo il blocco di attenzione. Il layer 1 ha in più il blocco PLE (subito
dopo gli stream di ingresso, dettagli sotto), che somma il suo `ple_out` agli
stream prima dell'attenzione; negli altri layer quel blocco manca.

```mermaid
flowchart TD
    tok([token id]) --> emb["WeightSource::embedding"]
    emb -->|"x [2048]"| ini["initial_streams<br/>(x ripetuto 4 volte)"]
    ini -->|"streams [8192]"| ple["PLE (solo layer 1)<br/>streams + ple_out"]
    tok -.->|"token id"| ple
    ple -->|"streams [8192]"| hc1["hyper connection<br/>(attn_hyper)"]
    hc1 -->|"mixed [2048]"| att["linear attention<br/>(Gated DeltaNet)"]
    att -->|"attn_out [2048]"| re1["reinject"]
    hc1 -->|"inject [4]"| re1
    ple -->|"streams [8192]"| re1
    re1 -->|"streams [8192]"| hc2["hyper connection<br/>(mlp_hyper)"]
    hc2 -->|"moe_input [2048]"| moe["MoE"]
    moe -->|"moe_out [2048]"| re2["reinject"]
    hc2 -->|"moe_inject [4]"| re2
    re1 -->|"streams [8192]"| re2
    re2 -->|"layer_out [8192]"| next([layer successivo])
    next:::future
    classDef future stroke-dasharray: 5 5
```

Nei layer diversi dal primo, `ini` è l'uscita del layer precedente (`model::forward`
passa `layer_out` al layer successivo) e il blocco PLE non c'è.

## PLE (src/ple.rs, solo layer 1)

```mermaid
flowchart TD
    tk(["token id"]) --> st["PleState<br/>2 token precedenti (EOS all'inizio e dopo un EOS)"]
    st -->|"t0, t1, t2"| nr["ngram_rows<br/>(t0·m0) xor (t1·m1) [xor (t2·m2)]<br/>offset + hash mod primo, 16 teste"]
    nr -->|"16 righe globali"| sl["shard_location<br/>shard = r / 1250028, locale = r % 1250028"]
    sl --> rd["WeightSource::slice<br/>16 letture da 128 (tabella da 41 GB mai caricata)"]
    rd -->|"embedding [2048]"| kp["project(key_proj) + norm_key<br/>group_rms_norm"]
    rd -->|"embedding [2048]"| vp["project(value_proj)"]
    kp -->|"key [4 × 2048]"| dot["key · query / √2048<br/>signed_sqrt_gate"]
    s(["streams [8192]"]) --> nq["norm_query<br/>group_rms_norm"]
    nq -->|"query [4 × 2048]"| dot
    dot -->|"gate [4]"| gv["gated[s] = gate[s] · value"]
    vp -->|"value [2048]"| gv
    gv -->|"gated [8192]"| nc["norm_conv"]
    nc -->|"conv_input [8192]"| cv["dilated_conv_step + SiLU<br/>kernel 4, dilation 3"]
    hist[("history<br/>9 × conv_input [8192]")] <-.-> cv
    gv --> add["ple_out = gated + conv"]
    cv -->|"conv [8192]"| add
    add -->|"ple_out [8192]"| sum["streams + ple_out"]
    s --> sum
    sum --> ns(["ple_streams [8192]: ingresso di attn_hyper"])
```

## Hyper connection: hyper_mix, injection_weights, reinject (src/hyper_connection.rs)

Stesse funzioni per `attn_hyper` e `mlp_hyper`, cambiano solo i pesi
(`HyperConnWeights::load(src, prefix)`).

```mermaid
flowchart TD
    s(["streams [8192]"]) --> fg["hyper_mix<br/>RMS per stream, down/up, media"]
    fg -->|"mixed [2048]"| blk([blocco: attenzione o MoE])
    fg -->|"normalized [8192]"| iw["injection_weights<br/>2 · sigmoid(block_inject · normalized / 4)"]
    blk -->|"out [2048]"| re["reinject<br/>stream[s] + inject[s] · out"]
    iw -->|"inject [4]"| re
    s --> re
    re --> ns(["nuovi streams [8192]"])
```

## Linear attention (Gated DeltaNet) (src/linear_attention.rs)

```mermaid
flowchart TD
    m(["mixed [2048]"]) --> pqkv["project(in_proj_qkv)"]
    m --> dg["delta_gates<br/>(GateWeights)"]
    m --> pz["project(in_proj_z)<br/>(OutputWeights)"]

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
    op --> out(["attn_out [2048]"])
```

## MoE (src/moe.rs)

```mermaid
flowchart TD
    x(["moe_input [2048]"]) --> rp["project(mlp.gate)"]
    rp -->|"router_logits [256]"| rt["route<br/>softmax, top-8, rinormalizza"]
    rt -->|"expert_ids [8], expert_weights [8]"| ex["routed_experts<br/>legge i soli 8 esperti scelti;<br/>gated_mlp: down(SiLU(gate) ⊙ up), somma pesata"]
    x --> ex
    x --> sh["shared_expert<br/>sigmoid(shared_expert_gate · x) · gated_mlp"]
    ex -->|"expert_out [2048]"| sum["somma"]
    sh -->|"shared_gate · shared_expert_out [2048]"| sum
    sum --> out(["moe_out [2048]"])
```

## Moduli e dipendenze

```mermaid
flowchart LR
    main["main.rs<br/>CLI e output JSON"] --> model["model.rs<br/>forward: un layer alla volta"]
    main --> weights
    model --> layer
    model --> hc
    layer["layer.rs<br/>Layer: composizione del layer"] --> hc["hyper_connection.rs<br/>hyper_mix, reinject, initial_streams"]
    layer --> la["linear_attention.rs<br/>Gated DeltaNet + LinearAttentionState"]
    layer --> moe["moe.rs<br/>router, esperti, esperto condiviso"]
    layer --> ple["ple.rs<br/>hash n-gram, PleState, ple_step"]
    ple --> cfg
    ple --> ops
    ple --> weights
    hc --> cfg["config.rs<br/>WIDTH, STREAMS, LAYERS, is_full_attention"]
    la --> cfg
    layer --> cfg
    moe --> cfg
    hc --> ops["ops.rs<br/>project, group_rms_norm, sigmoid, silu, softmax, softplus"]
    la --> ops
    moe --> ops
    hc --> weights
    la --> weights
    moe --> weights["weights.rs<br/>WeightSource"]
    layer --> weights
    model --> weights
    weights --> st["safetensors.rs<br/>Shard, Tensor"]
    weights -.->|"Extracts"| data[("data/*.safetensors")]
    weights -.->|"Checkpoint"| idx[("model.safetensors.index.json<br/>+ shard")]
```

`model::forward` esegue i layer uno alla volta: carica `Layer::load(src, indice)`, fa passare tutti
i token, poi scarta il layer prima di caricare il successivo. In memoria ci sono quindi i pesi di
un solo layer (la VM ha 7 GB di RAM, i 40 layer in FP32 non ci stanno); gli esperti restano letti
su richiesta dal `WeightSource`.
