# Le operazioni del layer 0, spiegate semplici

Tutto il layer 0 è costruito con poche operazioni che si ripetono. Qui sono
spiegate una alla volta, con il punto del codice in cui compaiono. Per il
flusso completo vedi [pipeline.md](pipeline.md).

## Prodotto matrice-vettore: quanto l'ingresso somiglia a ciascuna riga

`ops::project`. Ogni riga della matrice è un "modello di riferimento".
L'uscita `i` è il prodotto scalare tra la riga `i` e l'ingresso: grande se i
due vettori puntano nella stessa direzione, vicina a zero se non hanno nulla in
comune.

```
W = [[1, 0],     x = [3, 4]     W·x = [1·3 + 0·4,   = [3,
     [1, 1]]                           1·3 + 1·4]      7]
```

Esempio: `in_proj_a` ha 32 righe da 2048. Produce 32 punteggi, uno per testa V,
che dicono quanto il token attuale chiede a quella testa di dimenticare. Le
matrici sono i pesi imparati: è lì che sta la conoscenza del modello.

## Normalizzazione: conta la direzione, non la lunghezza

Si divide il vettore per la sua "grandezza", così i valori restano in una scala
controllata qualunque sia il token.

- **RMS norm** (`hyper_mix`): riporta la media dei quadrati a 1, poi moltiplica
  per `(1 + w)`, un peso imparato per ogni componente.
- **L2 norm** (`normalized_heads`): porta ogni testa a lunghezza 1. Dopo, il
  prodotto scalare tra Q e K è un puro confronto di direzioni (il coseno).

## Sigmoid moltiplicata elemento per elemento: una manopola del volume

`sigmoid` schiaccia qualunque numero in (0, 1). Moltiplicata per un vettore
decide, componente per componente, quanto lasciarlo passare: 0 spento, 1 tutto.

- In `hyper_mix` ognuno dei 4 stream ha la sua manopola.
- `beta` (`delta_gates`) è la manopola di "quanto scrivere in memoria".

## Down e poi up: un collo di bottiglia

In `hyper_mix` si passa da 8192 a 256 dimensioni e si torna a 8192. Costa molto
meno di una matrice 8192×8192 (4 milioni di parametri invece di 67) e costringe
il modello a riassumere l'essenziale prima di decidere le manopole.

## Convoluzione causale: una media pesata nel tempo

`conv_step`. Per ogni canale, separatamente:

```
uscita = w0·(3 token fa) + w1·(2 token fa) + w2·(1 token fa) + w3·(adesso)
```

poi SiLU (`z · sigmoid(z)`). Dà a Q, K e V un po' di contesto locale prima della
memoria vera e propria. `history` conserva le ultime 3 proiezioni grezze.

## Decay e beta: quanto dimenticare e quanto scrivere

`delta_gates`, un valore per testa V:

```
beta      = sigmoid(b)                              in (0, 1)
log_decay = -exp(A_log) · softplus(a + dt_bias)     sempre < 0
decay     = exp(log_decay)                          in (0, 1)
```

`exp(A_log)` è la velocità tipica di oblio di quella testa, `softplus(a +
dt_bias)` un passo temporale che dipende dal token. Il segno meno davanti a due
fattori positivi garantisce che la memoria possa solo affievolirsi. Per il
token 7: la testa 0 dimezza circa la memoria (`decay` 0.54), la testa 1 la
azzera (2·10⁻³⁴), la testa 2 la conserva (0.99998).

## Teste: dividere un vettore in pezzi indipendenti

Un vettore lungo viene tagliato in blocchi da 128. Ogni testa è un piccolo
sistema separato con la sua memoria, così il modello può seguire più
"argomenti" in parallelo. Q e K hanno 16 teste, V ne ha 32: ogni testa Q/K
serve due teste V consecutive (nel riferimento, `repeat_interleave`).

```mermaid
flowchart LR
    subgraph act["activated [8192] dopo conv_step"]
        direction TB
        Q["Q [2048]"]
        K["K [2048]"]
        V["V [4096]"]
    end

    Q -->|"16 × 128"| QH["Q teste [16, 128]<br/>L2 norm, scala 1/√128"]
    K -->|"16 × 128"| KH["K teste [16, 128]<br/>L2 norm"]
    V -->|"32 × 128"| VH["V teste [32, 128]"]

    subgraph pair0["testa Q/K 0"]
        direction TB
        q0["q₀ [128]<br/>k₀ [128]"]
    end
    subgraph pair1["testa Q/K 1"]
        direction TB
        q1["q₁ [128]<br/>k₁ [128]"]
    end
    subgraph pairN["testa Q/K 15"]
        direction TB
        q15["q₁₅ [128]<br/>k₁₅ [128]"]
    end

    QH --> q0 & q1 & q15
    KH --> q0 & q1 & q15

    q0 --> s0["testa V 0<br/>v₀ [128], decay₀, beta₀<br/>stato S₀ [128×128]"]
    q0 --> s1["testa V 1<br/>v₁ [128], decay₁, beta₁<br/>stato S₁ [128×128]"]
    q1 --> s2["testa V 2<br/>stato S₂ [128×128]"]
    q1 --> s3["testa V 3<br/>stato S₃ [128×128]"]
    q15 --> s30["testa V 30<br/>stato S₃₀ [128×128]"]
    q15 --> s31["testa V 31<br/>stato S₃₁ [128×128]"]
    VH -.-> s0 & s1 & s2 & s3 & s30 & s31
```

In tabella, per un token del layer 0:

| Grandezza | Shape | Teste | Da dove viene |
|---|---|---|---|
| Q | `[16, 128]` | 16 teste Q/K | `activated[0..2048]`, L2 norm × 1/√128 |
| K | `[16, 128]` | 16 teste Q/K | `activated[2048..4096]`, L2 norm |
| V | `[32, 128]` | 32 teste V | `activated[4096..8192]` |
| `decay`, `beta` | `[32]` | uno per testa V | `delta_gates(mixed)` |
| stato | `[32, 128, 128]` | uno per testa V | aggiornato a ogni token |
| `core_attn_out` | `[32, 128]` | uno per testa V | letto dallo stato aggiornato con q |

La testa V `h` usa la testa Q/K `h / 2` (divisione intera): le teste V 0 e 1
usano q₀ e k₀, le teste V 2 e 3 usano q₁ e k₁, e così via fino alle teste V 30 e
31 con q₁₅ e k₁₅.

## La regola delta (tappa 2)

`k ⊗ v` costruisce una matrice 128×128 dove la cella `(i, j)` vale `k[i]·v[j]`.
Sommarla alla memoria significa "associa questa chiave a questo valore".
Rileggerla con `Sᵀq` significa "dammi il valore associato a chiavi simili a
q", che è di nuovo un prodotto matrice-vettore. Ordine confermato sul
riferimento (`torch_recurrent_gated_delta_rule`), per ogni token e per la testa
V `h`, con `S` di forma `[k, v]` (`S[i][j]`), `g = log_decay` e `q`, `k` già
normalizzate:

```
S = S · exp(g)                       # dimentica (exp(g) = decay[h])
kv_mem[j] = Σᵢ S[i][j] · k[i]        # cosa la memoria associa già a k  (Sᵀk)
delta[j]  = (v[j] − kv_mem[j]) · beta[h]
S[i][j]  += k[i] · delta[j]          # scrivi la correzione (k ⊗ delta)
out[j]    = Σᵢ S[i][j] · q[i]        # leggi con la memoria già aggiornata (Sᵀq)
```

Si scrive la differenza `v − kv_mem`, non `v`: scrivere due volte la stessa
coppia `(k, v)` con `beta = 1` e `decay = 1` non raddoppia il valore, perché la
seconda volta `delta` è zero (c'è un test che lo mostra). La lettura avviene
dopo la scrittura, quindi `out` vede già il token corrente.

Layout in memoria: `[testa][k][v]`, cioè `[32, 128, 128]` come lo stato del
riferimento, con `S[i][j]` in `memoria[h·128·128 + i·128 + j]`. La testa V `h`
usa `q`, `k` della testa Q/K `h / 2` e la propria fetta
`value[h·128..(h+1)·128]`. L'uscita di tutte le teste, concatenata, è
`core_attn_out` `[32 × 128]`. Il riferimento reale (senza cache) usa la
versione a blocchi `torch_chunk_gated_delta_rule`, che dà gli stessi risultati
della ricorrenza token per token (differenza massima ~1e-8 sui nostri dati).

## Gate di uscita e reiniezione nei quattro stream (tappa 3)

La regola delta produce `core_attn_out` `[32 × 128]`. Per arrivare agli stream
che entrano nel blocco MoE servono tre passi.

**1. RMSNormGated: normalizzare e poi aprire un gate.** Dal vettore `mixed` si
calcola anche `z = in_proj_z · mixed` `[4096]`, letto come 32 teste da 128 come
`core_attn_out`. Per ogni testa `h`:

```
n  = core_attn_out_h / sqrt(mean(core_attn_out_h²) + 1e-6)
g_h = weight · n · sigmoid(z_h)
```

La normalizzazione dà alla testa lunghezza quadratica media 1 (come nelle altre
RMSNorm), poi `sigmoid(z)` è una manopola del volume per componente, decisa da
`z` e quindi dall'ingresso, non dalla regola delta. `weight` è `linear_attn.norm.weight`
`[128]`, lo stesso per tutte le teste. Attenzione: qui si moltiplica per `weight`,
**non** per `1 + weight` come in `hc_norm`. Il gate è `sigmoid` perché la config
ha `output_gate_type: "sigmoid"` (il valore predefinito della classe sarebbe `silu`).

**2. `out_proj`.** Le 32 teste `g_h` si concatenano in un vettore da 4096 e
`out_proj` `[2048, 4096]` lo riporta alla larghezza del modello:
`attn_out = out_proj · concat(g)` `[2048]`.

**3. Reiniezione nei quattro stream.** Non c'è un'unica corrente residua: i
quattro stream restano separati e ognuno riceve una parte diversa dell'uscita.
Dagli stream normalizzati da `hc_norm` (`[8192]`, gli stessi di `hyper_mix`):

```
inject[s]     = 2 · sigmoid(block_inject_weight[s] · normalizzati / 4)     s = 0..3
stream_nuovo[s] = stream[s] + inject[s] · attn_out
```

Il fattore 2 fa sì che `inject` stia in (0, 2): con logit 0 vale 1 e lo stream
riceve `attn_out` per intero, con un logit molto negativo quasi nulla. Gli
stream **non** normalizzati sono quelli che si aggiornano (la normalizzazione
serve solo a calcolare `mixed` e `inject`). Con i nostri token tre pesi su
quattro sono minuscoli: `attn_out` entra praticamente solo nel quarto stream.
I quattro stream aggiornati `[8192]` sono l'ingresso del blocco MoE.

## Il router del MoE: softmax, top-k e rinormalizzazione (tappa 4a)

Dopo la reiniezione, `mlp_hyper_connection` (la stessa classe di `hyper_mix`, con pesi propri)
combina i quattro stream in `moe_input` `[2048]`. Il router decide quali esperti lo elaborano:

```
logits = mlp.gate · moe_input                  [256], uno per esperto
p      = softmax(logits)                        p_i = exp(l_i - max) / somma_j exp(l_j - max)
top-8  = i 8 esperti con p più alta             (a parità, l'indice più basso)
peso_i = p_i / somma dei p dei top-8            somma 1 (norm_topk_prob, default True)
```

**Softmax.** Trasforma i logit in probabilità positive che sommano a 1; un logit più alto di
`ln 3` ≈ 1,1 vale una probabilità tre volte maggiore. Sottrarre il massimo non cambia il risultato
(si semplifica nel rapporto) ma tiene gli esponenti ≤ 0, così `exp` non va in overflow.

**Top-k e rinormalizzazione.** Si tengono solo 8 esperti su 256. Le loro probabilità, prese dalla
softmax su tutti i 256, sommano a meno di 1: la rinormalizzazione le divide per la loro somma, così
l'uscita del MoE è una media pesata degli 8 esperti scelti. Esempio: probabilità tenute [0.3, 0.1]
diventano [0.75, 0.25].

**Perché gli ID devono coincidere esattamente.** I pesi hanno un errore piccolo e tollerabile, ma la
*scelta* è discreta: se un errore numerico scambia l'8° e il 9° esperto, si esegue un esperto
diverso e l'uscita cambia in modo non piccolo. Per questo `expert_ids` si confronta senza tolleranza.
Quanto è robusta la scelta lo dice il **margine** tra la probabilità dell'8° e quella del 9°: l'oracolo
lo stampa per ogni token. Sui nostri dati è piccolo (da 4,5e-4 fino a 1,8e-6 per "the sky is"):
la scelta è vicina a un pareggio, ma l'errore del nostro calcolo (~1e-5 sui logit) è ancora più
piccolo, quindi gli ID coincidono.

## Gli esperti, l'esperto condiviso e l'uscita del layer (tappa 4b)

**SiLU.** `silu(x) = x · sigmoid(x)`: per x grande vale circa x, per x molto negativo circa 0, e in
mezzo è una curva liscia (silu(0) = 0, silu(ln 3) = 0,75 · ln 3). È la "manopola" della sigmoid
applicata al valore stesso: il segnale passa solo se è abbastanza positivo.

**MLP con gate.** Ogni esperto è un piccolo MLP a tre matrici, con 512 neuroni intermedi:

```
h   = SiLU(gate · x) ⊙ (up · x)     [512]  ⊙ = prodotto elemento per elemento
out = down · h                       [2048]
```

`gate · x` decide quanto lasciar passare di ogni componente di `up · x` (come la manopola del volume
vista sopra, ma con SiLU al posto della sigmoid); `down` torna da 512 a 2048. Nel checkpoint `gate` e
`up` dei 256 esperti stanno impilati in un unico tensore `gate_up_proj` `[256, 1024, 2048]`: per ogni esperto
le righe 0..512 sono `gate`, le righe 512..1024 sono `up`.

**Somma pesata.** I pesi sono quelli rinormalizzati del router: `expert_out = Σ peso_i · esperto_i(x)`
sugli 8 esperti scelti (gli altri 248 non vengono nemmeno calcolati: per questo il modello ha 35 miliardi
di parametri ma ne usa circa 3 per token).

**Esperto condiviso.** Un nono MLP dello stesso tipo (512 neuroni) che elabora **tutti** i token. Il suo
contributo è pesato da uno scalare appreso tra 0 e 1: `sigmoid(shared_expert_gate · x)`, con
`shared_expert_gate` di forma `[1, 2048]`. Quindi `moe_out = expert_out + sigmoid(g · x) · shared(x)`.

**Uscita del layer.** `moe_out` rientra nei quattro stream come l'uscita dell'attenzione:
`layer_out[s] = streams[s] + moe_inject[s] · moe_out` (la stessa `reinject`), con gli `streams`
aggiornati dopo l'attenzione.

**Perché gli esperti si leggono a richiesta.** Un solo layer ha 256 esperti da circa 12 MB in FP32
(3 GB in totale), ma per ogni token ne servono 8 (circa 100 MB). Caricarli tutti sprecherebbe memoria
e tempo di lettura; si leggono dal file, solo quelli scelti dal router, a ogni token. Tenerli in cache
tra un token e l'altro (molti si ripetono) è un'ottimizzazione per dopo.

# Componenti dei layer successivi

Il PLE (`src/ple.rs`) e la full attention con RoPE parziale (`src/full_attention.rs`, sezione in fondo) sono implementati.

## PLE: una grande tabella di "frasi" consultata al layer 1

PLE sta per *Per-Layer Embedding*: un embedding aggiuntivo che entra in un layer
specifico invece che all'inizio. In Qwen4 c'è un solo PLE, al layer 1
(`ple_layer_ids: [2]` nella config, contato da 1), e invece dei singoli token
usa gli **n-gram**: coppie e triple di token consecutivi.

L'embedding normale dice "cosa so del token `sky`". Il PLE dice "cosa so della
coppia `sky is` e della tripla `the sky is`". È una memoria lessicale: una
tabella enorme consultata quasi senza calcoli, perché è una lettura per indice.

Per ogni token (`Qwen4MoeTextNGramEmbedding`, `Qwen4MoeTextPLELayer`):

1. **Hash degli n-gram.** Bigramma (token corrente e precedente) e trigramma
   (corrente e due precedenti) diventano numeri: `id0·m0 XOR id1·m1 (XOR id2·m2)`,
   poi resto della divisione per la dimensione (prima) di ogni testa. I tre
   moltiplicatori `m` (`layer_multipliers`, I64 [3]) **non si ricalcolano**: la
   config ha `seed: null`, quindi vanno letti dal checkpoint
   (`layers.1.ple.ple_embedding.layer_multipliers`). Non esiste una riga per ogni
   coppia possibile (248320² combinazioni): l'hash le comprime in una tabella
   finita. Prima dell'inizio della sequenza (o dopo un `eos`) i token mancanti
   valgono `eos_token_id`.
2. **16 letture.** 8 "teste" per il bigramma e 8 per il trigramma. Ogni testa
   ha la sua tabella con un numero di righe **primo** e diverso (circa 10
   milioni): due n-gram che collidono in una testa difficilmente collidono
   anche nelle altre. Le tabelle sono una dopo l'altra in un unico indice
   globale (`ngram_heads_offsets`), quindi l'indice è `offset_testa + hash % primo`.
3. **Concatenazione.** 16 righe × 128 = un vettore da 2048. Le tabelle insieme
   hanno 160 003 584 righe (160 milioni più il padding a multipli di 512) × 128 =
   **41 GB** in BF16: è la parte che porta il checkpoint da 70 a 113 GB. Nel
   checkpoint la tabella è spezzata in **128 tensori**
   `ngram_embedding.shard_0..127.weight`, ciascuno [1 250 028, 128]; transformers li
   concatena lungo la dimensione 0 in ordine numerico di shard, quindi la riga
   globale `r` sta nello shard `r // 1250028`, riga `r % 1250028`.
4. **Iniezione con gate nei 4 stream.** Dal vettore si ottengono un **valore**
   `[2048]` (`value_proj`) e **4 chiavi**, una per stream (`key_proj`,
   `[8192]`, poi `norm_key`). Per ogni stream si confronta la chiave con lo stato
   attuale dello stream (`norm_query` dello stream, prodotto scalare diviso
   `sqrt(2048)`, radice con segno `sign(g)·sqrt(max(|g|, 1e-6))`, sigmoid): una
   manopola che decide quanto di quel valore lo stream accetta. Tutte le
   normalizzazioni (`norm_key`, `norm_query`, `norm_conv`) sono RMSNorm per gruppi
   di 2048 con peso `(1 + w)`.
5. **Contesto locale.** Il valore con gate viene normalizzato (`norm_conv`) e passa
   in una convoluzione depthwise causale con kernel 4 e *dilation* 3 (pesi
   `conv1d.weight` [8192, 1, 4]) seguita da SiLU: l'uscita al token `t` combina i
   token `t`, `t−3`, `t−6` e `t−9` (zero prima dell'inizio). Il risultato si
   somma al valore con gate (non normalizzato) e va aggiunto ai 4 stream prima
   dell'attenzione del layer 1.

Per "the sky is" servono 3 token × 16 righe = 48 righe da 128 valori, pochi KB,
anche se la tabella intera pesa 41 GB.

## RoPE parziale: la posizione come rotazione, su una parte della testa

**Il problema.** La full attention confronta ogni query con ogni chiave tramite
`q · k` e, da sola, non sa in che ordine stanno i token: "sky is the" e "the
sky is" sembrerebbero uguali. I layer Gated DeltaNet non ne hanno bisogno,
perché ricorrenza e convoluzione hanno già un ordine. La RoPE serve solo ai
**10 layer di full attention** (3, 7, 11, …, 39).

**RoPE (Rotary Position Embedding).** Le componenti di q e k si prendono a
coppie e ogni coppia viene **ruotata** di un angolo proporzionale alla
posizione:

```
posizione m, coppia i, frequenza fᵢ:
[x, y] → [x·cos(m·fᵢ) − y·sin(m·fᵢ),  x·sin(m·fᵢ) + y·cos(m·fᵢ)]
```

Ruotando q di `m·fᵢ` e k di `n·fᵢ`, il prodotto scalare dipende solo dalla
**differenza** `m − n`: l'attenzione sente la distanza relativa tra i token.
Le coppie hanno frequenze diverse: quelle veloci distinguono token vicini,
quelle lente coprono distanze lunghe. Con `rope_theta = 10 000 000` le più
lente sono lentissime, per arrivare a un milione di token di contesto.

**Parziale.** `partial_rotary_factor: 0.25` con `head_dim: 256`: si ruotano
solo le **prime 64 componenti** di ogni testa, le altre 192 restano intatte
(`q_rope, q_nope = q[..., :64], q[..., 64:]` in `apply_rotary_pos_emb`). Una
parte della testa confronta posizione e contenuto, il resto **solo il
contenuto**, a qualunque distanza.

**mRoPE.** `mrope_section: [11, 11, 10]` e `mrope_interleaved`: il modello è
multimodale e la posizione può avere 3 coordinate (tempo, altezza, larghezza).
11 + 11 + 10 = 32 coppie = 64 componenti. Per il **solo testo** le tre
coordinate coincidono con la posizione del token, quindi dovrebbe ridursi a una
RoPE normale sulle 64 componenti: da verificare sull'oracolo.

**Attenzione a `rotate_half`.** Nel riferimento la componente `i` è accoppiata
con la `i + 32` (prima metà con seconda metà), **non** con quella adiacente.
Le due convenzioni danno risultati diversi: è un errore classico.

## Full attention (tappa 8b): GQA, gate di uscita e cache KV

Il layer 3 (e 7, 11, …, 39) sostituisce la Gated DeltaNet con l'attenzione
classica, in `src/full_attention.rs`. I pezzi nuovi:

- **GQA (grouped query attention).** 16 teste di query ma solo 2 teste
  chiave/valore da 256: ogni gruppo di 8 teste di query legge la stessa testa
  KV (la testa `h` usa la KV `h / 8`). Si risparmia memoria nella cache e
  proiezioni più piccole (`k_proj` e `v_proj` sono [512, 2048]).
- **Punteggi.** Per la testa `h` e il token passato `i`: `q_h · k_i / 16`
  (16 = √256), poi softmax sui token `0..=p` e somma pesata dei valori.
  Non serve alcuna maschera: nella cache c'è solo il passato.
- **RoPE parziale.** Solo le prime 64 componenti di query e chiave ruotano (le
  coppie `(j, j+32)`, angolo `p · θ^(-2j/64)`, `θ = 10^7`); le altre 192 restano
  intatte. Per il solo testo la mRoPE coincide con la RoPE normale: l'oracolo
  lo conferma. Rust ripete i passaggi in f32 di torch (frequenze, poi
  angolo, poi coseno e seno) per avvicinarsi il più possibile ai suoi angoli.
- **Gate di uscita.** `q_proj` produce per ogni testa 512 valori: i primi 256
  sono la query, gli altri 256 un gate. L'uscita dell'attenzione si moltiplica
  per `sigmoid(gate)` (la "manopola del volume" vista per la Gated DeltaNet)
  prima di `o_proj`.
- **Cache KV.** Chiavi (già ruotate) e valori di ogni token si accumulano in
  `FullAttentionState`: è la memoria di questo layer, come la matrice S lo è
  per la Gated DeltaNet, ma **cresce** con la lunghezza della sequenza (2 × 512
  float per token e per layer).
- **Perché l'indexer non c'è.** L'indexer QSA sceglie quali blocchi di token
  passati guardare, per contesti lunghi. Fino a 2048 token li tiene tutti, cioè
  equivale alla maschera causale: l'oracolo lo esegue davvero e i test
  controllano che `indexer_selection` sia esattamente "ogni query vede 0..i".
  Il Rust rifiuta quindi le posizioni >= 2048 con un errore chiaro; il lavoro
  mancante è in `todo.md`.

## I logit e il token successivo (tappa 9)
Dopo il layer 39, il mixer finale riduce i quattro stream a un solo vettore `hidden` [2048]. Il `lm_head` è un prodotto
matrice-vettore come tutti gli altri (vedi il primo paragrafo): ha una riga da 2048 per ognuno dei 248320 token del
vocabolario e ogni riga dice quanto `hidden` "somiglia" a quel token. I 248320 numeri che ne escono sono i **logit**:
punteggi grezzi, non probabilità. Per ottenere probabilità si applica la softmax (come nel router), ma per scegliere
il token più probabile non serve: l'ordine dei logit è lo stesso delle probabilità, quindi basta l'**argmax**, cioè
l'id con il logit più alto (decodifica "greedy"). Il `top_k` tiene i primi 10.

Per "the sky is" il modello sceglie `' the'` (logit 15.90) e non `' blue'` (14.89, quarto). Non è un errore: questo
è un modello post-addestrato e qui lo usiamo senza chat template, cioè come se il testo fosse l'inizio di un
documento qualunque; una frase come "the sky is the limit" o "the sky is the color of..." è una continuazione
perfettamente plausibile, e il modello distribuisce la probabilità su molte (p 0.114 per `' the'`, 0.041 per
`' blue'`). Il controllo che conta non è che esca la parola "attesa", ma che il Rust dia gli stessi logit e la
stessa classifica dell'oracolo transformers: lo fa, con errore sull'ordine di 1e-5 contro margini di 1e-2.
