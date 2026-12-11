# Gate di lettura del layer 0 di Qwen4-35B-A3B

Eseguire nella directory gate:
```sh
cargo run --release
python verify.py
```
Il programma Rust restituisce il vettore di 2048 componenti in JSON. La verifica richiede NumPy.
Per leggere un altro ID da un checkpoint completo (la directory deve contenere `model.safetensors.index.json`, che indica lo shard di ogni tensore):
```sh
cargo run --release -- ./qwen4 42
```
Il file compatto contiene una copia dei tre tensori BF16 del gate di lettura e una sola riga della tabella degli embedding (ID originale 7, riga locale 0). Estratti via richieste HTTP Range dal checkpoint Qwen/Qwen4-35B-A3B, revisione c06f0c19d9411aba77f8d5948f69ae825c7161cb. La licenza originale è in data/LICENSE. Il calcolo avviene sulla CPU in FP32.

## Proiezione QKV del primo token
```sh
cargo run --release -- --qkv
python verify.py
```
Calcola il gate, la proiezione QKV, la convoluzione causale con storia zero e SiLU. Emette tre array JSON, prima della normalizzazione di Q e K nella regola delta. Il file data/qkv.safetensors contiene i due tensori BF16 originali dagli shard 31 e 32 della stessa revisione. Per un token iniziale diverso usare `cargo run --release -- --qkv ./qwen4 42`. CPU FP32. La ricorrenza e la gestione della storia tra token successivi sono passaggi successivi.

## Sequenze di token
`cargo run --release -- --tokens=7,7 --qkv` produce un oggetto Q/K/V per ciascuna posizione
della sequenza [7, 7], in un array JSON. Ogni posizione calcola embedding e `hyper_mix`; la
storia della convoluzione (`conv_step` tiene fino a tre proiezioni precedenti in ordine
temporale) è condivisa tra le posizioni. Senza `--tokens=` l'uscita è un solo valore (token 7).
`python verify.py` confronta le posizioni con una convoluzione NumPy.
`cargo test` controlla anche lo scorrimento della finestra dopo il quarto token.

### Opzioni della riga di comando
- `--tokens=A,B,C`: la sequenza di ID. Con gli estratti locali sono disponibili 7 e i tre ID
  di "the sky is" (1719, 12515, 369); per altri ID serve un checkpoint.
- Parti dell'uscita, combinabili: `--qkv` (query/key/value dopo la convoluzione), `--heads`
  (query/key/value come teste normalizzate), `--gates` (`log_decay`, `decay`, `beta`).
  `--qkv` e `--heads` insieme sono un errore (definiscono entrambi query/key/value).
  Senza nessuna parte l'uscita è il vettore `mixed`. Con più parti ogni posizione è un
  oggetto JSON con le chiavi corrispondenti.
- Argomenti posizionali: nessuno = estratti locali; `DIR` = checkpoint (richiede `--tokens=`);
  `DIR ID` = checkpoint con un solo token (forma storica, non combinabile con `--tokens=`).

```sh
cargo run --release -- --tokens=1719,12515,369 --qkv --gates
cargo run --release -- --tokens=1719,12515,369 --heads ./qwen4
```

## Teste per la regola delta
`cargo run --release -- --heads` prepara un token. Per due posizioni usare
`cargo run --release -- --tokens=7,7 --heads`. Ogni oggetto contiene query
[16, 128], key [16, 128] e value [32, 128]. Q e K sono normalizzate per
testa con x / sqrt(sum(x²) + 1e-6). Q è poi scalata per 1/sqrt(128).
Ogni testa Q/K h servirà le teste V 2h e 2h+1 nella ricorrenza.

## Oracolo transformers
`tools/reference.py` esegue i moduli ufficiali `qwen4_moe` di transformers sul layer 0
per la sequenza [7, 7] e salva le attivazioni in `data/golden_layer0.safetensors`.
`verify.py` confronta l'uscita Rust anche con questo file. L'ambiente Python si crea
seguendo le istruzioni in `tools/requirements.txt` (venv in `tools/.venv`, escluso da git).
`tools/extract.py` copia tensori interi dalla stessa revisione con richieste HTTP Range:
`data/gates.safetensors` contiene `in_proj_a`, `in_proj_b`, `A_log`, `dt_bias` del layer 0.

## Prompt reale "the sky is"
Gli ID del prompt si ottengono con `tools/tokens.py` (tiktoken, nessun token speciale; il file
`tiktoken.model` della stessa revisione viene scaricato una volta in `tools/.cache/`, escluso da git):
```sh
tools/.venv/bin/python -I tools/tokens.py "the sky is"   # ids: [1719, 12515, 369]
```
`tools/extract.py` accetta anche `NOME=I,J,K`: scarica solo le fette I, J, K lungo la dimensione 0
(righe di embedding, singoli esperti MoE) e registra gli indici nei metadati come `rows:NOME`.
`data/sky.safetensors` contiene le righe 1719, 12515, 369 della tabella degli embedding:
```sh
tools/.venv/bin/python -I tools/extract.py data/sky.safetensors \
    model.language_model.embed_tokens.weight=1719,12515,369
```
`data/golden_sky_layer0.safetensors` è l'oracolo del layer 0 per questi tre token (seq = 3):
```sh
tools/.venv/bin/python -I tools/reference.py --tokens 1719,12515,369 --out data/golden_sky_layer0.safetensors
```
`verify.py` ne controlla forme e distinzione tra le posizioni; Rust calcola ora tutte e tre le posizioni (`--tokens=1719,12515,369`, con `--qkv`, `--heads`, `--gates`) e `verify.py` le confronta con l'oracolo.

## Coefficienti della Gated DeltaNet
`cargo run --release -- --gates` restituisce `log_decay`, `decay` e `beta`, 32 valori
ciascuno, uno per testa V. Da non confondere con il gate di `hyper_mix` (prima `first_gate`), che mescola i
quattro stream. Formule del riferimento: `beta = sigmoid(in_proj_b · mixed)` e
`log_decay = -exp(A_log) · softplus(in_proj_a · mixed + dt_bias)`, `decay = exp(log_decay)`.
Non passano dalla convoluzione. Per gli shard: `cargo run --release -- --gates ./qwen4 42`
(il file giusto per ogni tensore viene letto da `model.safetensors.index.json`).
`cargo run --release -- --gates | jq '.decay[0]'` mostra il decadimento della testa 0.

## Struttura del codice
- `src/main.rs`: CLI (`Options`), ciclo per token e output JSON.
- `src/layer0.rs`: costanti dalla config, pesi raggruppati per ramo (`HyperConnWeights`,
  `QkvWeights`, `GateWeights`), `Layer0::step` che calcola un token aggiornando
  `Layer0State`, e le funzioni di calcolo con i loro test.
- `src/ops.rs`: `project`, `sigmoid`, `softplus`.
- `src/weights.rs`: `WeightSource`, cioè estratti locali o checkpoint con indice.
- `src/safetensors.rs`: lettore del formato.
- `docs/pipeline.md`: diagrammi Mermaid del flusso dei dati e dei moduli.
- `docs/concetti.md`: le operazioni spiegate in modo semplice e il diagramma delle teste.

Per provare il ramo checkpoint senza scaricarlo, `tools/make_test_shards.py DIR` crea un
finto checkpoint dagli estratti (stessi nomi di file e indice). La tabella ha righe vere per gli ID 7, 1719, 12515, 369. Le uscite di
`cargo run --release -- [flag] DIR 7` (o `--tokens=... [flag] DIR`) devono coincidere con quelle senza `DIR`.
