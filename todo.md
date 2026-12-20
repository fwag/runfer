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
