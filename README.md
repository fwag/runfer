# Gate di lettura del layer 0 di Qwen4-35B-A3B

Eseguire nella directory gate:
```sh
cargo run --release
python verify.py
```
Il programma Rust stampa un array JSON con un oggetto per ogni posizione della sequenza (senza argomenti: il solo token 7). Ogni oggetto contiene sempre tutte le grandezze del layer 0 (dall'embedding fino ai quattro stream in uscita dal layer, incluso il blocco MoE con esperti e esperto condiviso), descritte più sotto. La verifica richiede NumPy.
I 256 esperti di un layer pesano circa 3 GB in FP32: non si caricano in blocco. A ogni token
si leggono dal file solo gli 8 scelti dal router (circa 12 MB ciascuno in FP32); mantenerli in
memoria tra un token e l'altro è un'ottimizzazione futura. Gli esperti di `data/moe_experts.safetensors`
sono quelli scelti per i due prompt di prova: per altri token serve estrarre i nuovi ID.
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
- `moe_inject` [4]: i pesi di reiniezione di `mlp_hyper_connection` (per l'uscita del MoE).
- `router_logits` [256]: `mlp.gate · moe_input`, un logit per esperto.
- `expert_ids` [8]: gli ID dei top-8 esperti per probabilità decrescente (interi; l'oracolo li
  salva come float32, esatti sotto 2^24). Devono coincidere **esattamente** con l'oracolo.
- `expert_weights` [8]: le probabilità softmax dei top-8, rinormalizzate a somma 1.
- `expert_out` [2048]: la somma pesata (con `expert_weights`) degli 8 esperti scelti,
  ciascuno `down · (SiLU(gate · x) ⊙ up · x)` con `x = moe_input`.
- `shared_expert_out` [2048]: l'uscita dell'esperto condiviso (stessa forma di MLP, 512 neuroni
  intermedi), prima del suo gate.
- `shared_gate` [1]: `sigmoid(shared_expert_gate · moe_input)`, lo scalare che pesa l'esperto condiviso.
- `moe_out` [2048]: `expert_out + shared_gate · shared_expert_out`.
- `layer_out` [8192]: i quattro stream dopo l'intero layer, cioè `streams + moe_inject · moe_out`
  (stessa `reinject` usata dopo l'attenzione). È l'ingresso del layer 1.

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
- `--layers=N` (default 1): esegue i primi N layer, uno alla volta (`model::forward`), e stampa
  l'uscita dell'**ultimo**. Con il default l'uscita è quella del layer 0, invariata. Con `--layers=2`
  gli oggetti sono quelli del layer 1 (con `--layers=3` quelli del layer 2, senza PLE; con `--layers=4` quelli del layer 3, a full attention, con le chiavi `q_proj_query`, `gate`, `query`, `key`, `value`, `query_rope`, `key_rope`, `attn_weights`, `core_attn_out`, `gated`, `attn_out` al posto di quelle della linear attention) (sui suoi stream reali, cioè sull'uscita del layer precedente calcolata da Rust)
  e contengono anche le chiavi del PLE (vedi sotto). Servono i file di `data/cache/` (vedi "Layer 1 e PLE"); `WeightSource::extracts()` apre, oltre ai file di `data/`, **tutti** i `*.safetensors` di `data/cache/` in ordine di nome (un layer nuovo non richiede modifiche al codice; senza la cartella il layer 0 funziona) e rifiuta un nome di tensore presente in due file, salvo che sia parziale (`rows:`) in entrambi: vedi "Una sequenza qualsiasi";
  gli indici >= 40 sono rifiutati con un errore, così come le posizioni >= 2048 nei layer a full attention (l'indexer QSA non c'è, vedi `todo.md`).
- Argomento posizionale facoltativo `DIR`: legge i pesi da un checkpoint completo invece che
  dagli estratti in `data/`.
- Le vecchie opzioni `--qkv`, `--heads`, `--gates`, `--two-tokens` e la forma `DIR ID` non
  esistono più: sono un errore.

```sh
cargo run --release -- --tokens=1719,12515,369 --layers=2 | jq '.[0].ngram_rows'
cargo run --release -- --tokens=1719,12515,369 | jq '.[1].decay[0]'
cargo run --release -- --tokens=1719,12515,369 ./qwen4 | jq '.[2].beta | length'
```

## Teste per la regola delta
Le chiavi `query_heads` [16, 128] e `key_heads` [16, 128] contengono Q e K normalizzate per
testa con x / sqrt(sum(x²) + 1e-6). Q è poi scalata per 1/sqrt(128). Il `value` [4096] si legge
come 32 teste da 128 (`value` a blocchi di 128). Ogni testa Q/K h serve le teste V 2h e 2h+1
nella ricorrenza. Esempio: `cargo run --release -- --tokens=7,7 | jq '.[0].query_heads[0][:3]'`.

## Oracolo transformers
`tools/reference.py` esegue il vero `Qwen4MoeTextDecoderLayer` di transformers (layer 0, completo: router, 256 esperti
veri, esperto condiviso e il suo gate) e cattura i valori intermedi con hook,
per la sequenza [7, 7] e salva le attivazioni in `data/golden_layer0.safetensors`.
`verify.py` confronta l'uscita Rust anche con questo file, tensore per tensore (stesso nome della chiave JSON). L'ambiente Python si crea
seguendo le istruzioni in `tools/requirements.txt` (venv in `tools/.venv`, escluso da git).
`tools/extract.py` copia tensori interi dalla stessa revisione con richieste HTTP Range:
`data/gates.safetensors` contiene `in_proj_a`, `in_proj_b`, `A_log`, `dt_bias` del layer 0.
`data/moe_router.safetensors` contiene i pesi BF16 del router del layer 0: `mlp.gate.weight`
[256, 2048] (shard 33) e i quattro tensori di `mlp_hyper_connection` (`hc_norm` e
`input_mix_weight_up` nello shard 31, `input_mix_weight_down` nell'11, `block_inject_weight` nel 33).
`data/moe_experts.safetensors` contiene i pesi BF16 del MoE del layer 0: i 32 esperti scelti dal
router nelle due sequenze di prova (`experts.gate_up_proj` [32, 1024, 2048] dallo shard 11 e
`experts.down_proj` [32, 2048, 512] dallo shard 12, con gli ID originali nei metadati `rows:`) più
l'esperto condiviso (`shared_expert.{gate,up,down}_proj.weight`) e `shared_expert_gate.weight` [1, 2048]
dallo shard 32. L'oracolo crea gli esperti a 256 con `torch.empty` (non occupa memoria finché non si
scrive), copia le 32 fette estratte al loro indice originale e si ferma con un errore chiaro se il router
sceglie un esperto non estratto (in quel caso rieseguire `tools/extract.py` con i nuovi ID).
Usa l'implementazione `eager` di `Qwen4MoeTextExperts` (il ciclo sugli esperti che si legge nella classe).
Nessun peso resta casuale: il caricamento è rigoroso. `shared_gate` è la sigmoide del logit catturato
dall'hook su `shared_expert_gate`, come fa `Qwen4MoeTextSparseMoeBlock.forward`.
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
tools/.venv/bin/python -I tools/reference.py --tokens 1719,12515,369 --out 'data/golden_sky_layer{k}.safetensors'
```
`verify.py` ne controlla forme e distinzione tra le posizioni; Rust calcola tutte e tre le posizioni (`--tokens=1719,12515,369`) e `verify.py` confronta ogni tensore dell'oracolo con la chiave Rust dello stesso nome.

## Layer 1 e PLE (cache non versionata)
Stato: **tutti i 40 layer** sono implementati in Rust e coincidono con l'oracolo (`--layers=40`, prompt "the sky is"), entro la tolleranza descritta sotto. Il caso peggiore è il layer 35: `attn_out` ha errore relativo 1.02e-5 isolato e 1.25e-5 end to end (max|e| = 0.98: rumore di somma FP32 su un tensore piccolo ottenuto da ingressi grandi), `shared_expert_out` 1.2e-5 end to end. L'errore relativo `||a-e||/||e||` di `layer_out` end to end è piatto, circa 2.5e-6 su tutti i layer (il massimo assoluto cresce fino a 8.4e-5 solo perché gli stream raggiungono ~40 di modulo); gli `expert_ids` sono esatti in tutti i layer, sia isolati sia end to end. Un forward sui 40 layer richiede circa 18 s e 285 MB. Layer 3, 7, ..., 39 sono full attention, gli altri linear attention.
Il layer 1 è ancora `linear_attention`, ma ha in più il blocco PLE (prima dell'attenzione). I suoi pesi
non stanno in `data/` (la quota LFS di GitHub è 1 GB) ma in `data/cache/`, escluso da git
(`/data/cache/` in `.gitignore`). Si rigenera con `tools/prepare_layer.py 1` (solo richieste HTTP Range
tramite `tools/extract.py`, circa 266 MB; vedi "Preparare un layer"):
- `data/cache/layer1.safetensors`: tutti i tensori di `model.language_model.layers.1.` tranne gli esperti
  e le 128 tabelle n-gram, compresi i buffer I64 `layer_multipliers` [3], `ngram_heads_offsets` [16] e
  `ngram_heads_vocab_sizes` [16] (`extract.py` copia i byte grezzi, quindi l'I64 resta tale). I
  moltiplicatori non si possono ricalcolare (`seed: null` nella config): si leggono dal checkpoint.
- `data/cache/ngram_layer1.safetensors`: le 48 righe n-gram della sequenza (3 token × 16 teste, tutte
  distinte), ognuna estratta dal suo shard `ple_embedding.ngram_embedding.shard_N.weight` (BF16
  [1250028, 128]) con `NOME=i,j,k` (indici locali nei metadati `rows:`).
- `data/cache/experts_layer1.safetensors`: i 21 esperti scelti dal router del layer 1.

La tabella è divisa in 128 shard da 1 250 028 righe, concatenati in ordine numerico (config
`split_ngram_parts: 128`): la riga globale `r` sta nello shard `r // 1250028`, riga `r % 1250028`.
L'oracolo non alloca la tabella (82 GB): il vero `Qwen4MoeTextNGramEmbedding.forward` calcola gli
indici con il proprio hashing e il solo `nn.Embedding` è sostituito da un modulo che li registra e
restituisce le righe estratte (o si ferma elencando le righe mancanti e le specifiche di `extract.py`).
Le righe che servono si vedono con `tools/reference.py --tokens 1719,12515,369 --layers 2 --print-ngram-specs`
(hashing ufficiale, nessuna tabella); `prepare_layer.py` le ottiene in modo programmatico.
`data/golden_sky_layer1.safetensors` ([3, ...]) ha le stesse chiavi del layer 0 e in più: `ngram_rows`
[3, 16] **int64** (gli indici arrivano a 1,6·10⁸, oltre 2²⁴: in float32 non sarebbero esatti),
`ple_embedding` [3, 2048], `ple_gate` [3, 4] (sigmoide del gate con radice con segno, catturata dalla
vera `torch.sigmoid` chiamata nel PLE, senza ricalcolo), `ple_out` [3, 8192], `ple_streams` [3, 8192]
(stream dopo il PLE) e, per il debug, `ple_key_proj`, `ple_key`, `ple_value`, `ple_query`,
`ple_conv_input` (uscita di `norm_conv`) e `ple_conv` (convoluzione + SiLU). Il layer 1 parte da
`layer_out` del layer 0 con uno stato ricorrente nuovo e riceve `ple_input_ids` = gli ID dei token
([1, seq], int64, come `Qwen4MoeTextModel`).

### Preparare un layer (`tools/prepare_layer.py N`)
Per un layer N >= 1 basta un comando, a patto che i layer 1..N-1 siano già preparati
(altrimenti elenca i file mancanti):
```sh
tools/.venv/bin/python -I tools/prepare_layer.py 2        # --cache DIR, --force, --golden-out PATTERN
```
Passi, ognuno saltato se il suo file esiste già (salvo `--force`):
1. `data/cache/layer{N}.safetensors`: tutti i tensori di `model.language_model.layers.{N}.` tranne
   `mlp.experts.*` e le tabelle n-gram (i nomi vengono dall'indice del checkpoint);
2. `data/cache/ngram_layer{N}.safetensors`: le righe n-gram della sequenza, solo per i layer con PLE (oggi il 1);
3. `data/cache/experts_layer{N}.safetensors`: gli esperti scelti dal router del layer N. Si scoprono
   eseguendo l'oracolo sui layer 0..N con `--report-experts FILE` (si ferma dopo il router dell'ultimo
   layer e scrive un JSON con ID, p8, p9 e margine per token): gli esperti del layer N si conoscono
   solo dopo aver eseguito i layer precedenti con i loro esperti veri;
4. `data/golden_sky_layer{N}.safetensors` (versionato), da una seconda esecuzione dell'oracolo.

Alla fine stampa dimensioni, ID degli esperti per token con il margine tra l'8° e il 9° e il tempo.

Il layer 3 è il primo a full attention (nella config `indexed_attention`; poi 7, 11, ..., 39). L'**oracolo**
lo supporta: esegue il vero `Qwen4MoeTextAttention` in modalità eager con `position_embeddings` e maschera
costruiti come fa `Qwen4MoeTextModel.forward`. Il golden ha, oltre alle chiavi comuni, `q_proj_query`,
`gate`, `query`/`key`/`value` (prima di RoPE), `query_rope`/`key_rope`, `attn_weights` [16, seq, seq],
`core_attn_out`, `gated` (ingresso di `o_proj`) e `indexer_selection` (int64, indici KV con -1 per gli slot
vuoti). L'oracolo verifica anche che l'indexer, sotto il budget di 2048 token, equivalga alla maschera
causale, e che un RoPE scritto a mano coincida con quello della libreria. Il **Rust** esegue il layer 3 (`src/full_attention.rs`, stage 8b) con la
normale maschera causale, senza indexer (in `todo.md`): i test e `verify.py` confrontano tutte le chiavi del golden
e controllano che `indexer_selection` sia la selezione causale (la query i vede esattamente 0..i). I tensori
`self_attn.indexer.*` non vengono letti. Con `--layers=4` il Rust impiega circa 1 s e 280 MB di RAM sul prompt "the sky is".
Layout della cache: `data/cache/layer{N}.safetensors`, `experts_layer{N}.safetensors` e, per il layer con PLE,
`ngram_layer{N}.safetensors` (non versionata). I golden versionati sono `data/golden_layer0.safetensors`
([7, 7]) e `data/golden_sky_layer0` … `golden_sky_layer3` (sequenza "the sky is").

Opzioni dell'oracolo (`tools/reference.py`): `--layers N` esegue i layer 0..N-1 in sequenza (uno solo in memoria,
ognuno sull'uscita del precedente); `--cache DIR` (default `data/cache`); `--golden-layers 0,1` sceglie quali golden scrivere
(default: solo l'ultimo layer eseguito); `--out PATTERN` con `{k}` (default `data/golden_layer{k}.safetensors` per [7, 7],
`data/golden_sky_layer{k}.safetensors` altrimenti); `--report-experts FILE`; `--print-ngram-specs`.

### Il PLE in Rust (`src/ple.rs`)
Il layer 1 è implementato: `cargo run --release -- --tokens=1719,12515,369 --layers=2` stampa gli
oggetti del layer 1, che oltre alle chiavi del layer 0 hanno quelle del PLE con gli stessi nomi del
file oracolo: `ngram_rows` [16] (interi, le righe globali della tabella), `ple_embedding` [2048],
`ple_key_proj`, `ple_key` [8192], `ple_value` [2048], `ple_query` [8192], `ple_gate` [4],
`ple_conv_input`, `ple_conv`, `ple_out`, `ple_streams` [8192]. Al layer 0 queste chiavi non ci sono
(l'uscita di default è identica a prima, byte per byte).
- Il PLE gira **prima** dell'attenzione e il suo `ple_out` si somma agli stream: `mixed` del layer 1
  si calcola da `ple_streams`.
- La convoluzione dilatata (kernel 4, dilation 3) è la `F.conv1d(padding=(k-1)·d, dilation=d)` troncata
  alle prime `seq` uscite, come in `causal_conv1d_fn` di transformers: `out[t] = w[3]·x[t] + w[2]·x[t-3]
  + w[1]·x[t-6] + w[0]·x[t-9]`, con zero prima dell'inizio (la storia tiene gli ultimi 9 `ple_conv_input`).
- I token precedenti per l'hash sono EOS (248044) prima dell'inizio e **dopo ogni EOS** il contesto
  riparte (`_shift_right_ignore_eos`).
- Test: hash, riparto dopo EOS, mappa riga globale -> shard, radice con segno e convoluzione con
  valori calcolati a mano; poi due test contro l'oracolo su tutti i layer preparati:
  `every_prepared_layer_isolated_matches_the_oracle` (ogni layer k >= 1 riceve il `layer_out` **oracolo**
  del layer k-1) e `all_prepared_layers_end_to_end_match_the_oracle` (**un solo** `model::forward` sui layer
  0..=K, con K il layer più profondo preparato in modo consecutivo, poi il confronto di ogni layer con il suo
  golden: costo O(N) invece di O(N²)). Entrambi raccolgono i fallimenti di tutti i layer e asserzionano alla
  fine, stampando una riga per layer (errore relativo peggiore e chiave); i layer senza i file di
  `data/cache/` vengono **saltati** nominando `tools/prepare_layer.py k`. Tutte le chiavi del golden sono confrontate
  (nei layer a full attention anche `attn_weights`, e `indexer_selection` con la selezione causale); `expert_ids`,
  `ngram_rows` e la selezione dell'indexer sono esatti.
- **Tolleranza**, uguale in Rust (`compare_with_golden`) e in `verify.py`: per ogni chiave
  `|a - e| <= ATOL * max(1, max|e|) + RTOL * |e|` elemento per elemento, con ATOL = RTOL = 1e-4 (sopra il rumore peggiore misurato per elemento, 4.9e-5), **e**
  `||a - e|| / ||e|| <= 2e-5` (il limite era 1e-5, alzato dopo aver misurato il caso peggiore, 1.25e-5 al layer 35). La parte assoluta scala con la grandezza del tensore perché ogni uscita è
  una catena di prodotti scalari FP32 su 2048-8192 termini: l'ordine di somma sposta il risultato di
  qualche ulp *della grandezza dei termini*, non del risultato, e negli strati profondi gli stream arrivano
  a ~40. Misurato: con ingressi oracolo esatti, 35 layer su 36 (4..39) passavano il vecchio criterio fisso
  2e-5 + 2e-5|e|; il layer 35 falliva già alla prima operazione (`mixed`: 3.5e-5 con max|e| 4.9). End to
  end l'errore relativo è piatto a ~2.5e-6 mentre il massimo assoluto sale a 8.4e-5 solo perché i valori
  sono più grandi. Le decisioni discrete (esperti scelti, righe n-gram, indexer) restano esatte.
- Margini del router più stretti osservati (differenza tra l'ultimo esperto scelto e il primo escluso):
  layer 34, token " is": 5.6e-7; layer 20: 7.0e-6; layer 19: 9.5e-6; layer 8: 9.8e-6. Il Rust sceglie comunque
  gli stessi esperti dell'oracolo.
  `verify.py` controlla con la CLI (`--layers=k+1`) i layer 1, 2, 3 e il più profondo preparato (39 se c'è tutto),
  e stampa quali layer ha controllato o saltato: farlo per ogni k sarebbe O(N²) (~6 minuti).
- Il finto checkpoint (`tools/make_test_shards.py`) resta solo per il layer 0: le 128 tabelle n-gram
  pesano 41 GB. Il percorso `Checkpoint` del PLE (nomi dei tensori shard, riga globale -> shard e riga locale)
  è coperto dal test unitario della mappa, non da una prova end to end.

## La testa del modello (mixer finale e `lm_head`)
Dopo il layer 39 non c'è una norma finale separata: `hyper_connection_mixer` è un `Qwen4MoeTextGatedResidual`
senza il ramo di iniezione (`use_combine=False`). Fa `hc_norm` sui 4 stream (8192), poi
`sigmoid(up(silu(down(x) / 4)))` come peso per ogni stream e ne restituisce la media pesata: `hidden` [2048].
Il `lm_head` è `nn.Linear(2048, 248320, bias=False)` con peso proprio (`tie_word_embeddings` è falso): 1 GB in BF16,
quindi l'oracolo calcola i logit a blocchi di 16384 righe (conversione in FP32 per blocco, 2 GB evitati) e
verifica su un blocco che un vero `nn.Linear` dia gli stessi bit. Picco di memoria dell'oracolo: 1.8 GB.

Preparazione (richiede i 40 layer già pronti): `tools/.venv/bin/python -I tools/prepare_head.py` scarica
`data/cache/head.safetensors` (8 MB) e `data/cache/lm_head.safetensors` (970 MB), poi esegue
`tools/reference.py --layers 40 --head` e scrive `data/golden_sky_head.safetensors` (`hidden`, `logits`,
`top_ids`, `top_logits`). Nella stessa esecuzione verifica che lo stream in ingresso al mixer sia identico
(`torch.equal`) al `layer_out` del golden del layer 39 e che il golden del layer 39 rigenerato sia identico a quello
in `data/`. Dura circa 40 s.

Risultato per "the sky is" (posizione 2): il token previsto è `' the'` (id 279, logit 15.90, p 0.114), **non**
`' blue'`. Margine top1 - top2 (`' not'`, 15.26): 0.644. Seguono `' a'` (15.08), `' blue'` (id 6105, 14.89,
p 0.041, quarto), `' falling'`, `' dark'`. Posizione 0: `'-dom'` (11.59); posizione 1: `'.'` (16.36, margine 0.274 su `','`).

### La testa in Rust (tappa 9b): il modello gira per intero
Con tutti i 40 layer preparati e i dati della testa, il programma esegue l'intero modello e stampa i logit
del token successivo:
```sh
cargo run --release -- --layers=40 --head --tokens=1719,12515,369 > target/scratch/head.json
# stderr: next token: 279
jq '.[2] | {next_token, top_ids, top_logits}' target/scratch/head.json
```
`--head` è valido solo con `--layers=40`. L'uscita è un array JSON con un oggetto per posizione e le chiavi
`hidden` [2048], `logits` [248320], `top_ids` [10], `top_logits` [10] (come i tensori di
`data/golden_sky_head.safetensors`) e `next_token` (l'id con il logit più alto). Su stderr una riga
`next token: ID` con la previsione dell'ultima posizione (in Rust non c'è il tokenizer: si stampa solo l'id;
`tools/tokens.py` lo decodifica). Con "the sky is" il token successivo è **279 (`' the'`)**, come l'oracolo;
`' blue'` (6105) è quarto. Tempo e memoria misurati: circa 17 s e 285 MB di picco per i 40 layer più la testa
sui 3 token (il picco resta quello di un layer, la testa non lo supera).

#### Il risultato leggibile: `--top=N`
Il JSON da 14 MB non è comodo da leggere. `--top=N` (implica la testa, quindi serve `--layers=40`; N da 1 a 248320)
stampa invece una tabella con gli N candidati più probabili per il token dopo il prompt: id, testo, logit e
probabilità (softmax dei logit su tutto il vocabolario, in f64 con sottrazione del massimo).
```sh
cargo run --release -- --layers=40 --top=10 --tokens=1719,12515,369
```
```
prompt: "the sky is"  (tokens 1719, 12515, 369)
next token candidates:
   1. id    279  " the"         logit 15.9049  p 11.36%
   2. id    524  " not"         logit 15.2610  p 5.97%
   3. id    264  " a"           logit 15.0761  p 4.96%
   4. id   6105  " blue"        logit 14.8910  p 4.12%
   5. id  15218  " falling"     logit 14.7567  p 3.60%
   ...
```
Con `--all-positions` (solo insieme a `--top`) la tabella è stampata per ogni posizione, preceduta da
`after "the":`, `after "the sky":`, ... (cosa prevede il modello dopo ogni prefisso del prompt).
Il testo dei token viene da `tools/.cache/tiktoken.model` (`src/vocab.rs`; una riga per token: `<base64> <id>`).
Il file si scarica con `tools/.venv/bin/python -I tools/tokens.py "the sky is"`; se manca, Rust stampa solo gli id e
un suggerimento su stderr (non scarica nulla). Il testo è mostrato con la notazione `{:?}` (spazi, a capo e
caratteri di controllo visibili); un token che da solo non è UTF-8 valido (carattere multibyte spezzato) appare come
U+FFFD, e gli id oltre la fine del file sono token speciali, stampati `<special ID>`.

`lm_head` (970 MB in BF16) non si carica mai per intero in FP32 (sarebbero 2 GB): `Shard::read_rows` /
`WeightSource::rows` leggono un intervallo di righe, `head::run_head` ne legge 16384 alla volta (128 MB in FP32) e
applica ogni blocco ai vettori `hidden` di tutte le posizioni, così il file si legge una volta sola.
Il mixer finale riusa `hyper_mix`: i pesi `hc_norm`/`down`/`up` sono ora la struct `MixWeights`, che
`HyperConnWeights` contiene insieme a `inject` (il mixer non ha il ramo di iniezione).

Accordo con l'oracolo (isolata: testa alimentata con il `layer_out` golden del layer 39; end to end: con il nostro
`layer_out`): `hidden` errore massimo 1.1e-5 / 6.5e-5, norma relativa 2.1e-7 / 1.7e-6; `logits` errore massimo
2.7e-5 / 3.1e-5, norma relativa 1.0e-6 / 2.4e-6 (logit fino a 16.4). I top-10 id coincidono esattamente alle tre posizioni.
Il margine più piccolo tra due logit adiacenti del top-10 è 1.7e-2, cioè più di 500 volte l'errore misurato: il
controllo esatto è robusto. In caso di parità esatta `top_k` tiene l'id minore (torch.topk non specifica l'ordine).

## Una sequenza qualsiasi (non solo "the sky is")
Gli estratti di `data/` e `data/cache/` coprono i token del prompt "the sky is" (1719, 12515, 369). Per un'altra
sequenza, ad esempio "the sky is the" (`1719,12515,369,279`), mancano la riga di embedding, gli esperti che il router
sceglie per i token nuovi in ognuno dei 40 layer e le righe n-gram del PLE (layer 1). Per causalità le posizioni già
note non cambiano: serve solo ciò che il token nuovo tocca. Un solo comando prepara tutto:
```sh
tools/.venv/bin/python -I tools/prepare_sequence.py --tokens 1719,12515,369,279
cargo run --release -- --layers=40 --top=10 --tokens=1719,12515,369,279
```
`prepare_sequence.py` esegue, in ordine, la riga di embedding, `prepare_layer.py k --no-golden` per k = 0..39 e
`prepare_head.py` (un'unica esecuzione dell'oracolo sui 40 layer e sulla testa). Alla fine stampa i primi 10 candidati
dell'oracolo per l'ultima posizione e i file creati. È ripetibile: i file già presenti per la sequenza vengono saltati.
Si può preparare anche un solo layer: `prepare_layer.py N --tokens ... [--no-golden] [--force]` (N = 0 è ammesso per
le sequenze diverse dal prompt "sky").

**Nomi dei file.** Una sequenza diversa dal prompt "sky" ha un'etichetta `TAG` = primi 8 caratteri esadecimali dello
SHA-1 degli ID separati da virgola (`1719,12515,369,279` -> `85cb97a7`); gli ID stanno anche nei metadati `sequence`
dei file. I file contengono **solo ciò che manca** nei file esistenti (niente viene scaricato due volte) e non
vengono scritti se non manca nulla; `data/` non viene mai modificato (nemmeno per il layer 0):
- `data/cache/embedding.TAG.safetensors`: le righe di embedding mancanti;
- `data/cache/experts_layer{k}.TAG.safetensors`, k = 0..39: gli esperti mancanti (nel layer 0 si aggiungono a
  `data/moe_experts.safetensors`);
- `data/cache/ngram_layer1.TAG.safetensors`: le righe n-gram mancanti;
- `data/cache/golden_TAG_layer{k}.safetensors` e `golden_TAG_head.safetensors`: i golden dell'oracolo (`prepare_layer.py`
  li scrive per ogni layer salvo `--no-golden`; `prepare_sequence.py` solo quelli del layer 39 e della testa).
I file del prompt "sky" mantengono i nomi di sempre.

**Come si legge.** Un tensore parziale (con metadati `rows:NOME`) può essere diviso in più file. Rust
(`WeightSource::slice`) cerca l'indice nel primo file che lo elenca (prima `data/`, poi `data/cache/` in ordine di nome) e,
se manca, elenca gli indici disponibili in tutti i file. Un tensore **senza** `rows:` in due file resta un errore. I file
`golden_*` di `data/cache/` non sono pesi e `extracts()` li salta. L'oracolo fa lo stesso (`cache_files()` in
`tools/reference.py`: `experts_layer1.safetensors` più `experts_layer1.*.safetensors`; un glob a prefisso `experts_layer1*`
prenderebbe per errore anche `experts_layer10`).

**Versionato e no.** Nulla di tutto ciò è versionato: `data/cache/` è in `.gitignore`. I golden `data/golden_sky_*` restano i soli versionati.

**Costi misurati** ("the sky is the", 4 token): 18 minuti in tutto (1088 s, di cui circa 40 s per la testa), 17-47 s per layer (per scoprire gli esperti del layer k l'oracolo
esegue i layer 0..k, ma il costo è dominato da quello fisso: caricamento dei pesi e download degli esperti); download: 725 MB (esperti: 12-30 MB per layer, `lm_head` e i pesi dei layer erano già in cache);
RAM dell'oracolo: 1.7 GB al massimo. Poi `cargo run --release -- --layers=40 --top=10` impiega 18 s e 285 MB.

Risultato per "the sky is the" (oracolo e Rust coincidono): `' limit'` (id 3798, logit 18.00, p 0.827), `' only'` (14.32, 0.021),
`' same'` (13.21, 0.007), `' sky'`, `' best'`, `' limits'`, `' limiting'`, `' place'`, `' blue'` (id 6105, 12.10, p 0.002), `' absolute'`:
"the sky is the limit". Rust contro oracolo: ID dei primi 10 identici; logit con errore relativo 2.4e-6 (massimo assoluto 3.6e-5);
`layer_out` del layer 39 con errore relativo 2.7e-6 e `expert_ids` esatti in tutti i layer.

## Coefficienti della Gated DeltaNet
Le chiavi `log_decay`, `decay` e `beta` hanno 32 valori ciascuna, uno per testa V. Da non confondere con il gate di `hyper_mix` (prima `first_gate`), che mescola i
quattro stream. Formule del riferimento: `beta = sigmoid(in_proj_b · mixed)` e
`log_decay = -exp(A_log) · softplus(in_proj_a · mixed + dt_bias)`, `decay = exp(log_decay)`.
Non passano dalla convoluzione. Per gli shard: `cargo run --release -- --tokens=42 ./qwen4`
(il file giusto per ogni tensore viene letto da `model.safetensors.index.json`).
`cargo run --release | jq '.[0].decay[0]'` mostra il decadimento della testa 0 del token 7.

## Struttura del codice
- `src/main.rs`: CLI (`Options`, con `--tokens`, `--layers`, `--head`, `--top` e `--all-positions`) e output JSON dell'ultimo layer eseguito; chiama `model::forward`.
- `src/head.rs`: la testa del modello: `HeadWeights` (il mixer finale), `final_mix`, `run_head` (mixer + `lm_head` a blocchi di righe, per tutte le posizioni), `chunked_logits`, `top_k`, `HeadOutputs`. Attivata da `--head` in `main.rs`.
- `src/vocab.rs`: `Vocab`, il vocabolario (`tools/.cache/tiktoken.model`): `load`, `parse`, `decode`, `decode_all`, con un decodificatore base64 scritto a mano. Usato da `--top`.
- `src/model.rs`: `forward(src, tokens, layers)`, l'esecuzione layer per layer. L'ordine è "layer-major": un layer elabora tutti i token, poi viene scartato e si carica il successivo, così in memoria ci sono i pesi di un solo layer alla volta (la VM ha 7 GB di RAM e i 40 layer in FP32 non ci stanno). Restituisce le uscite per layer e per token.
- `src/config.rs`: costanti del modello condivise da più moduli (`WIDTH`, `STREAMS`, `RMS_NORM_EPS`, `LAYERS`, `FULL_ATTENTION_INTERVAL`, quelle della full attention: `ATTN_HEADS`, `KV_HEADS`, `ATTN_HEAD_DIM`, `ROPE_THETA`, `ROTARY_DIM`, `INDEXER_BUDGET`, e quelle del PLE: `NGRAM_SIZE`, `HEADS_PER_NGRAM`, `EOS_TOKEN`,
  `PLE_CONV_KERNEL`, `PLE_CONV_DILATION`, `SPLIT_NGRAM_PARTS`, `NGRAM_VOCAB_DIVISOR`, `PLE_LAYER`),
  ciascuna con il nome del `config.json`, e `is_full_attention(indice)`.
- `src/ple.rs`: blocco PLE: `PleWeights`, `ngram_rows` (hash), `shard_location` (riga globale -> shard e riga locale),
  `rows_per_shard`, `signed_sqrt` / `signed_sqrt_gate`, `dilated_conv_step`, lo stato `PleState` (due token precedenti e storia
  della convoluzione), `ple_step` e `PleOutputs`.
- `src/hyper_connection.rs`: `MixWeights` (norm, down, up: tutto ciò che serve a `hyper_mix`, usato anche dal mixer finale), `HyperConnWeights` (`MixWeights` più `inject`, con prefisso), `hyper_mix`, `injection_weights`,
  `reinject` e `initial_streams` (i quattro stream esistono solo per le hyper connection).
- `src/linear_attention.rs`: blocco Gated DeltaNet: `LinearAttentionWeights` (che raggruppa `QkvWeights`, `GateWeights`, `OutputWeights`),
  `conv_step`, `normalized_heads`, `delta_gates`, `delta_rule_step`, `gated_rms_norm`, lo stato
  ricorrente `LinearAttentionState` (storia della convoluzione e memoria) e `linear_attention_step`.
- `src/full_attention.rs`: blocco di full attention (GQA con RoPE parziale, gate di uscita, cache KV): `FullAttentionWeights`,
  `rope_angles` e `apply_rope`, `attend_head` (una testa sulla cache), lo stato `FullAttentionState` (la cache KV),
  `full_attention_step` e `FullAttentionOutputs`. Rifiuta le posizioni >= `INDEXER_BUDGET`.
- `src/moe.rs`: blocco MoE: `MoeWeights` (router, esperto condiviso e nomi dei tensori degli esperti), `RouterWeights`, `SharedExpertWeights`, `route` (top-8 del router),
  `gated_mlp`, `routed_experts` (legge dal `WeightSource` gli 8 esperti scelti), `shared_expert`
  e `moe_step`.
- `src/layer.rs`: `Layer`, `LayerState` (stato dell'attenzione e, al layer 1, del PLE) e `TokenOutputs`; le enum `Attention`, `AttentionState` e `AttentionOutputs` scelgono tra linear e full attention in base a `is_full_attention`; `Layer::load(src, indice)` costruisce il prefisso `model.language_model.layers.{indice}.`, carica il PLE al layer 1 e rifiuta gli indici >= 40; `Layer::step(token, stream, stato, src)` compone PLE (se c'è), hyper connection, attenzione
  (lineare o full) e MoE per un token; contiene i test contro l'oracolo (prompt "the sky is": tutti i layer preparati, isolati e end to end con un solo forward).
- `src/test_util.rs`: helper condivisi dai test (solo `cfg(test)`).
- `src/ops.rs`: `project`, `group_rms_norm` (RMSNorm per gruppi con `(1 + w)`, usata da `hyper_mix` e dal PLE), `sigmoid`, `silu`, `softmax`, `softplus`.
- `src/weights.rs`: `WeightSource`, cioè estratti locali (più tutti i `*.safetensors` di `data/cache/` se esistono) o checkpoint con indice; `rows` legge un intervallo di righe di una matrice 2D (`lm_head`) senza passare da `slice`: rifiuta gli estratti parziali (`rows:NAME`); `slice` legge
  una fetta lungo la dimensione 0 per indice originale, anche se gli indici sono divisi tra più file (riga di embedding, esperto, riga di una tabella n-gram); `tensor_i64` legge i buffer I64 del PLE.
- `src/safetensors.rs`: lettore del formato; `read_rows` legge un intervallo di righe di una matrice 2D (BF16/F32 -> f32); `read_i64` legge i tensori I64 senza passare per f32 (i float li rifiutano).
- `docs/pipeline.md`: diagrammi Mermaid del flusso dei dati e dei moduli.
- `docs/concetti.md`: le operazioni spiegate in modo semplice e il diagramma delle teste.

Per provare il ramo checkpoint senza scaricarlo, `tools/make_test_shards.py DIR` crea un
finto checkpoint dagli estratti (stessi nomi di file e indice). La tabella ha righe vere per gli ID 7, 1719, 12515, 369;
i due tensori degli esperti hanno 256 fette (zeri tranne i 32 estratti, al loro indice originale): circa 1,5 GB,
quindi usare una directory su disco (`target/fake_ckpt`, `target/` è escluso da git), non un `/tmp` in RAM. Le uscite di
`cargo run --release -- --tokens=... DIR` devono coincidere con quelle senza `DIR`.
