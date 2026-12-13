# Gate di lettura del layer 0 di Qwen4-35B-A3B

Eseguire nella directory gate:
```sh
cargo run --release
python verify.py
```
Il programma Rust stampa un array JSON con un oggetto per ogni posizione della sequenza (senza argomenti: il solo token 7). Ogni oggetto contiene sempre tutte le grandezze del layer 0 (fino ai quattro stream prima del blocco MoE e al router del MoE), descritte più sotto. La verifica richiede NumPy.
Per leggere un altro ID da un checkpoint completo (la directory deve contenere `model.safetensors.index.json`, che indica lo shard di ogni tensore):
```sh
cargo run --release -- --tokens=42 ./qwen4
```
Il file compatto contiene una copia dei tre tensori BF16 del gate di lettura; le righe della tabella degli embedding stanno in `data/embedding.safetensors` (ID originali 7, 1719, 12515, 369). Estratti via richieste HTTP Range dal checkpoint Qwen/Qwen4-35B-A3B, revisione c06f0c19d9411aba77f8d5948f69ae825c7161cb. La licenza originale è in data/LICENSE. Il calcolo avviene sulla CPU in FP32.

## Uscita del programma
```sh
cargo run --release -- --tokens=7,7 | jq '.[1].query[:3]'
python verify.py
```
L'uscita è sempre un array JSON con un oggetto per posizione, anche per un solo token. Le chiavi
hanno lo stesso nome dei tensori dei file oracolo `data/golden_*.safetensors`:
- `mixed` [2048]: l'uscita di `hyper_mix` (la media pesata dei quattro stream normalizzati).
- `query` [2048], `key` [2048], `value` [4096]: proiezione QKV, convoluzione causale e SiLU, prima
  della normalizzazione della regola delta. Il file data/qkv.safetensors contiene i due tensori
  BF16 originali dagli shard 31 e 32 della stessa revisione.
- `query_heads` [16][128], `key_heads` [16][128]: Q e K divise in teste e normalizzate per testa
  (vedi sotto). Il `value` in teste è `value` letto a blocchi di 128 (32 teste).
- `log_decay`, `decay`, `beta` [32]: i coefficienti della Gated DeltaNet (vedi sotto).
- `core_attn_out` [32][128]: l'uscita della regola delta, una riga per testa V, letta dalla
  memoria ricorrente dopo l'aggiornamento di questo token.
- `z` [4096]: `in_proj_z · mixed`, il gate di uscita (32 teste da 128).
- `attn_out` [2048]: l'uscita del blocco di attenzione: `core_attn_out` normalizzato per testa,
  moltiplicato per `sigmoid(z)` e proiettato da `out_proj` (vedi `docs/concetti.md`).
- `inject` [4]: i pesi `2 · sigmoid(block_inject_weight · stream_normalizzati / 4)` con cui
  `attn_out` rientra in ciascuno dei quattro stream.
- `streams` [8192]: i quattro stream (4 × 2048, appiattiti) dopo la reiniezione, cioè l'ingresso
  del blocco MoE. Al layer 0 gli stream di partenza sono l'embedding ripetuto quattro volte.
  Nota: per questi token tre dei quattro pesi `inject` sono minuscoli (meno di 1e-12), quindi
  `attn_out` entra di fatto solo nel quarto stream.
- `moe_input` [2048]: l'uscita di `mlp_hyper_connection` (stessa classe `GatedResidual`, pesi propri)
  applicata ai nuovi stream: l'ingresso del blocco MoE.
- `moe_inject` [4]: i pesi di reiniezione di `mlp_hyper_connection` (per l'uscita del MoE, tappa 4b).
- `router_logits` [256]: `mlp.gate · moe_input`, un logit per esperto.
- `expert_ids` [8]: gli ID dei top-8 esperti per probabilità decrescente (interi; l'oracolo li
  salva come float32, esatti sotto 2^24). Devono coincidere **esattamente** con l'oracolo.
- `expert_weights` [8]: le probabilità softmax dei top-8, rinormalizzate a somma 1.
  Gli esperti veri non sono ancora calcolati (tappa 4b): per ora c'è solo il router.

Ogni posizione parte dall'embedding ripetuto quattro volte (`initial_streams`) e calcola `hyper_mix`; la storia della convoluzione (`conv_step` tiene
fino a tre proiezioni precedenti in ordine temporale) è condivisa tra le posizioni.
`python verify.py` esegue Rust una volta per sequenza (7, 7,7 e 1719,12515,369) e confronta le
posizioni con NumPy e con l'oracolo. `cargo test` controlla anche lo scorrimento della finestra
dopo il quarto token e lo stato della memoria ricorrente `[32, 128, 128]` dopo ciascun token di
"the sky is" contro il tensore `state` dell'oracolo (troppo grande per il JSON, quindi non è
nell'uscita). CPU FP32.

### Opzioni della riga di comando
- `--tokens=A,B,C`: la sequenza di ID. Con gli estratti locali sono disponibili 7 e i tre ID
  di "the sky is" (1719, 12515, 369); per altri ID serve un checkpoint.
- Senza `--tokens=` la sequenza è il solo token 7.
- Argomento posizionale facoltativo `DIR`: legge i pesi da un checkpoint completo invece che
  dagli estratti in `data/`.
- Le vecchie opzioni `--qkv`, `--heads`, `--gates`, `--two-tokens` e la forma `DIR ID` non
  esistono più: sono un errore.

```sh
cargo run --release -- --tokens=1719,12515,369 | jq '.[1].decay[0]'
cargo run --release -- --tokens=1719,12515,369 ./qwen4 | jq '.[2].beta | length'
```

## Teste per la regola delta
Le chiavi `query_heads` [16, 128] e `key_heads` [16, 128] contengono Q e K normalizzate per
testa con x / sqrt(sum(x²) + 1e-6). Q è poi scalata per 1/sqrt(128). Il `value` [4096] si legge
come 32 teste da 128 (`value` a blocchi di 128). Ogni testa Q/K h serve le teste V 2h e 2h+1
nella ricorrenza. Esempio: `cargo run --release -- --tokens=7,7 | jq '.[0].query_heads[0][:3]'`.

## Oracolo transformers
`tools/reference.py` esegue il vero `Qwen4MoeTextDecoderLayer` di transformers (layer 0, con router vero a 256 esperti
e esperti sostituiti da uno stub a zeri: girano dopo tutti i punti salvati) e cattura i valori intermedi con hook,
per la sequenza [7, 7] e salva le attivazioni in `data/golden_layer0.safetensors`.
`verify.py` confronta l'uscita Rust anche con questo file, tensore per tensore (stesso nome della chiave JSON). L'ambiente Python si crea
seguendo le istruzioni in `tools/requirements.txt` (venv in `tools/.venv`, escluso da git).
`tools/extract.py` copia tensori interi dalla stessa revisione con richieste HTTP Range:
`data/gates.safetensors` contiene `in_proj_a`, `in_proj_b`, `A_log`, `dt_bias` del layer 0.
`data/moe_router.safetensors` contiene i pesi BF16 del router del layer 0: `mlp.gate.weight`
[256, 2048] (shard 33) e i quattro tensori di `mlp_hyper_connection` (`hc_norm` e
`input_mix_weight_up` nello shard 31, `input_mix_weight_down` nell'11, `block_inject_weight` nel 33).
Nell'oracolo il router è quello vero a 256 esperti; gli esperti sono sostituiti da uno stub che
restituisce zeri (girano dopo tutti i punti salvati).
`data/attn_out.safetensors` contiene `in_proj_z`, `linear_attn.norm`, `out_proj` e `block_inject_weight` (tutti BF16, shard 33).

## Prompt reale "the sky is"
Gli ID del prompt si ottengono con `tools/tokens.py` (tiktoken, nessun token speciale; il file
`tiktoken.model` della stessa revisione viene scaricato una volta in `tools/.cache/`, escluso da git):
```sh
tools/.venv/bin/python -I tools/tokens.py "the sky is"   # ids: [1719, 12515, 369]
```
`tools/extract.py` accetta anche `NOME=I,J,K`: scarica solo le fette I, J, K lungo la dimensione 0
(righe di embedding, singoli esperti MoE) e registra gli indici nei metadati come `rows:NOME`.
`data/embedding.safetensors` contiene le righe 7, 1719, 12515, 369 della tabella degli embedding
(gli ID originali sono nei metadati `rows:`):
```sh
tools/.venv/bin/python -I tools/extract.py data/embedding.safetensors \
    model.language_model.embed_tokens.weight=7,1719,12515,369
```
`data/golden_sky_layer0.safetensors` è l'oracolo del layer 0 per questi tre token (seq = 3):
```sh
tools/.venv/bin/python -I tools/reference.py --tokens 1719,12515,369 --out data/golden_sky_layer0.safetensors
```
`verify.py` ne controlla forme e distinzione tra le posizioni; Rust calcola tutte e tre le posizioni (`--tokens=1719,12515,369`) e `verify.py` confronta ogni tensore dell'oracolo con la chiave Rust dello stesso nome.

## Coefficienti della Gated DeltaNet
Le chiavi `log_decay`, `decay` e `beta` hanno 32 valori ciascuna, uno per testa V. Da non confondere con il gate di `hyper_mix` (prima `first_gate`), che mescola i
quattro stream. Formule del riferimento: `beta = sigmoid(in_proj_b · mixed)` e
`log_decay = -exp(A_log) · softplus(in_proj_a · mixed + dt_bias)`, `decay = exp(log_decay)`.
Non passano dalla convoluzione. Per gli shard: `cargo run --release -- --tokens=42 ./qwen4`
(il file giusto per ogni tensore viene letto da `model.safetensors.index.json`).
`cargo run --release | jq '.[0].decay[0]'` mostra il decadimento della testa 0 del token 7.

## Struttura del codice
- `src/main.rs`: CLI (`Options`), ciclo per token e output JSON.
- `src/layer0.rs`: costanti dalla config, pesi raggruppati per ramo (`HyperConnWeights`,
  `QkvWeights`, `GateWeights`, `OutputWeights`, `RouterWeights`), `route` (top-8 del router), `Layer0::step` che calcola un token a partire
  dai quattro stream aggiornando `Layer0State`, e le funzioni di calcolo con i loro test.
- `src/ops.rs`: `project`, `sigmoid`, `softmax`, `softplus`.
- `src/weights.rs`: `WeightSource`, cioè estratti locali o checkpoint con indice.
- `src/safetensors.rs`: lettore del formato.
- `docs/pipeline.md`: diagrammi Mermaid del flusso dei dati e dei moduli.
- `docs/concetti.md`: le operazioni spiegate in modo semplice e il diagramma delle teste.

Per provare il ramo checkpoint senza scaricarlo, `tools/make_test_shards.py DIR` crea un
finto checkpoint dagli estratti (stessi nomi di file e indice). La tabella ha righe vere per gli ID 7, 1719, 12515, 369. Le uscite di
`cargo run --release -- --tokens=... DIR` devono coincidere con quelle senza `DIR`.
