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

## Due token consecutivi identici
`cargo run --release -- --two-tokens` produce due oggetti Q/K/V per la sequenza [7, 7].
Il layer 0 riusa la stessa proiezione grezza per isolare la convoluzione.
conv_step mantiene fino a tre proiezioni precedenti in ordine temporale.
`python verify.py` confronta entrambe le posizioni con una convoluzione NumPy.
`cargo test` controlla anche lo scorrimento della finestra dopo il quarto token.

## Teste per la regola delta
`cargo run --release -- --heads` prepara un token. Per due posizioni usare
`cargo run --release -- --two-tokens --heads`. Ogni oggetto contiene query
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

## Coefficienti della Gated DeltaNet
`cargo run --release -- --gates` restituisce `log_decay`, `decay` e `beta`, 32 valori
ciascuno, uno per testa V. Da non confondere con il gate di `hyper_mix` (prima `first_gate`), che mescola i
quattro stream. Formule del riferimento: `beta = sigmoid(in_proj_b · mixed)` e
`log_decay = -exp(A_log) · softplus(in_proj_a · mixed + dt_bias)`, `decay = exp(log_decay)`.
Non passano dalla convoluzione. Per gli shard: `cargo run --release -- --gates ./qwen4 42`
(il file giusto per ogni tensore viene letto da `model.safetensors.index.json`).
`cargo run --release -- --gates | jq '.decay[0]'` mostra il decadimento della testa 0.

## Struttura del codice
- `src/main.rs`: CLI e output JSON.
- `src/layer0.rs`: costanti dalla config, pesi raggruppati per ramo (`HyperConnWeights`,
  `QkvWeights`, `GateWeights`) e funzioni di calcolo con i loro test.
- `src/ops.rs`: `project`, `sigmoid`, `softplus`.
- `src/weights.rs`: `WeightSource`, cioè estratti locali o checkpoint con indice.
- `src/safetensors.rs`: lettore del formato.
- `docs/pipeline.md`: diagrammi Mermaid del flusso dei dati e dei moduli.
- `docs/concetti.md`: le operazioni spiegate in modo semplice e il diagramma delle teste.

Per provare il ramo checkpoint senza scaricarlo, `tools/make_test_shards.py DIR` crea un
finto checkpoint dagli estratti (stessi nomi di file e indice). Le uscite di
`cargo run --release -- [flag] DIR 7` devono coincidere con quelle senza `DIR 7`.
