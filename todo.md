# TODO

## Indexer QSA dei layer full attention (3, 7, …, 39)

Il Rust **non implementa** `Qwen4MoeTextQSAIndexer` (`self_attn.indexer.*`:
`index_qk_proj` [640, 2048], `q_layernorm`, `k_layernorm`).

Perché per ora non serve: l'indexer raggruppa i token passati in blocchi da 4
(`indexer_compress_ratio`), dà un punteggio a ogni blocco e tiene i migliori fino a
`indexer_budget` = 2048 token, più il blocco incompleto in corso. Finché i blocchi
completi valgono al massimo 2048 token, li tiene **tutti**: la selezione coincide con
la normale maschera causale (vedi `select_compression_indices` e `select_topk_indices`
in `modeling_qwen4_moe.py`). L'oracolo esegue l'indexer vero, quindi il confronto con
i golden verifica anche questa equivalenza.

Da fare quando servono contesti lunghi (V100):
- proiezione q/k dell'indexer (4 teste q + 1 testa k, da 128), norm e RoPE;
- compressione dei k per blocchi da 4 (media → norm → RoPE della posizione d'inizio
  del blocco) e cache dei blocchi compressi;
- punteggi `relu(q·k)` sommati sulle teste / √128, top-k dei blocchi, coda incompleta;
- attention solo sui token selezionati;
- un golden con più di 2048 token per verificarlo.

Fino ad allora il Rust deve rifiutare con un errore chiaro le sequenze più lunghe
del budget.

## Prossimi passi

### 1a. Ciclo di decodifica (prefill + decode), FP32
- `forward` (prefill, per layer come oggi) restituisce anche gli stati dei 40 layer:
  memoria DeltaNet, KV cache, storia del PLE.
- `decode_step(token, stati)`: un token attraversa i layer 0..39 aggiornando gli stati,
  poi la testa; il token previsto rientra come ingresso.
- Pesi forniti da un `LayerProvider`: per ora ricarica il layer k da disco a ogni richiesta
  (nella VM i 40 layer densi in FP32 sono ~7 GB); dopo, pesi residenti (host, GPU).
- Verifica esatta: prefill di "the sky is" + `decode_step(" the")` deve dare gli stessi
  logit di `forward` su "the sky is the" (già preparata, tag `85cb97a7`).
- Generazione libera non possibile con gli estratti: serve il checkpoint completo.

### 1b. Template di chat
- ID dei token speciali (`<|im_start|>`, `<|im_end|>`, ...) da `tokenizer_config.json`
  della stessa revisione, scaricato come dato (non eseguito).
- Ogni token nuovo richiede esperti e righe n-gram: con gli estratti ~20 min a token
  (`tools/prepare_sequence.py`); il primo token generato probabilmente non sarà " blue"
  ("The", "Blue" o un token di ragionamento): serve il ciclo di decodifica.

### 2. CPU ottimizzata (AMD Zen 4: AVX-512, BF16, VNNI)
- Pesi tenuti in BF16 (`mmap` dei safetensors, niente copie) e prodotti scalari con
  `VDPBF16PS` (BF16 × BF16, accumulo FP32): metà memoria, nessuna conversione.
- `std::arch` + `#[target_feature]` + `is_x86_feature_detected!` per i nuclei caldi
  (`project`, esperti, `lm_head`); thread sulle righe e sugli esperti.
- Riferimento: l'attuale `project` FP32; misurare token/s e banda raggiunta.
- Limite: il decode è limitato dalla banda di memoria, ~6.6 GB letti per token in BF16
  (esperti 2.0 + parti dense 3.6 + `lm_head` 1.0).

### 3. Quantizzazione (INT8 / Q4, VNNI)
- Passo separato, misurato contro FP32 (spostamento dei logit, top-k uguali).
- INT8 ~36 GB, Q4 ~19 GB: il modello intero sta nei 64 GB dell'host.
- Per token: INT8 ~3.3 GB, Q4 ~1.8 GB letti.

### 4. V100 (CUDA)
- Volta non ha BF16 in hardware: FP16 (range max 65504) o FP32; ~71 GB in FP16 su 4×32 GB.
- Pesi residenti in memoria GPU; prefill limitato dal calcolo, decode dalla banda.

### Pulizia
- `cargo fmt --check` fallisce dalla tappa 8c (test in `src/layer.rs`).
- 22 avvisi di `cargo clippy` da rivedere.
