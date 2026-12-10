# Piano per Codex — inference engine Qwen4-35B-A3B in Rust

## Obiettivo

Realizzare un inference engine per Qwen4-35B-A3B. Verificare la correttezza su CPU in FP32, quindi portare l’esecuzione su quattro NVIDIA V100 da 32 GB. Procedere per incrementi abbastanza piccoli da poter revisionare insieme il codice Rust e la matematica.

## Punto di partenza

Estrarre [qwen4-heads.zip](https://chatgpt.com/library?file_id=libfile_76573b887f148191baddbe1970e41b29&account_id=personal) ed entrare nella directory `gate`. Il progetto include il lettore Safetensors, i pesi estratti dal checkpoint, `src/main.rs` e `verify.py`. Il percorso attuale del layer 0 arriva dall’embedding alle teste Q, K e V dopo proiezione, convoluzione causale, SiLU e normalizzazione per testa di Q e K. Il comando seguente elabora due posizioni consecutive della sequenza `[7, 7]`.

```bash
cargo run --release -- --two-tokens --heads
```

## Primo incarico — calcolare decay e beta

1. **Verificare il punto di partenza.** Eseguire `cargo test` e `python3 verify.py`. Leggere `first_gate`, `project`, `conv_step` e `normalized_heads`. Individuare il vettore `mixed` di 2048 componenti restituito da `first_gate`. Nel `main` si chiama `output`.
2. **Ricostruire il calcolo dal riferimento Qwen4.** Identificare i nomi e le shape esatte dei tensori del layer 0, l’ordine delle proiezioni e delle attivazioni ed eventuali bias. Verificare se il riferimento restituisce il decadimento in forma logaritmica. Nominare esplicitamente `log_decay` il valore logaritmico e `decay` il moltiplicatore applicato alla memoria.
3. **Estrarre i pesi necessari.** Usare la stessa revisione del checkpoint indicata nel README. Supportare sia l’estratto locale per il token 7 sia la lettura dagli shard per il percorso `checkpoint_dir token_id`. Verificare le shape durante il caricamento.
4. **Aggiungere il calcolo in Rust.** Riutilizzare `project` dove appropriato. L’ingresso è `mixed[2048]`. Le uscite sono due vettori da 32 scalari, uno per testa V. Aggiungere una modalità CLI `--gates` che li renda ispezionabili con `jq`. Distinguere questi coefficienti della Gated DeltaNet dal gate che combina i quattro stream.
5. **Verificare e consegnare.** Estendere `verify.py` con un calcolo NumPy indipendente a partire dai pesi estratti. Confrontare tutti i 32 valori di entrambe le uscite, riportare l’errore assoluto massimo e verificare le modalità CLI esistenti. Consegnare il progetto aggiornato, il comando per riprodurre il risultato e una spiegazione delle nuove righe seguendo la testa 0 dall’ingresso ai due coefficienti.

**Criterio di completamento.** Dal progetto estratto in una directory pulita si possono calcolare i coefficienti del token 7 usando i pesi inclusi, confrontarli con NumPy e ripetere i test precedenti. Fermarsi qui per la revisione del codice prima di introdurre la memoria ricorrente.

## Roadmap dopo la revisione

| Tappa | Implementazione | Verifica |
|---|---|---|
| 2. Memoria Gated DeltaNet | Introdurre uno stato di forma `[32, 128, 128]` per layer e sequenza. Per ogni testa V usare la testa Q/K corrispondente. Applicare il decadimento, aggiornare lo stato con K e V e leggerlo con Q nell’ordine del riferimento. | Confrontare stato e uscita dopo ciascuna di due posizioni. Provare anche due token distinti per rilevare il riuso accidentale del primo input. |
| 3. Uscita dell’attenzione | Implementare il gate di uscita, la normalizzazione, la proiezione finale e la reiniezione nei quattro stream residui. | Confrontare i quattro stream con il riferimento subito prima del blocco MoE. |
| 4. Primo layer completo | Implementare il router MoE, gli esperti selezionati, l’esperto condiviso e il secondo aggiornamento residuo. | Confrontare gli ID degli esperti scelti, i loro coefficienti e l’uscita completa del layer 0. |
| 5. Primo token generato su CPU | Generalizzare il caricamento ai 40 layer. Implementare il ramo di attenzione con KV cache e indexer, il contributo n-gram nel layer previsto, il mixer finale e la proiezione sul vocabolario con `lm_head`. | Dati gli stessi ID di prompt, confrontare i logits con il riferimento e verificare il token scelto da `argmax`. |
| 6. Generazione da testo | Collegare tokenizer e template chat, prefill, decode incrementale, gestione dello stato per sequenza e arresto su EOS. | Confrontare i logits del decode incrementale con quelli ottenuti ricalcolando lo stesso prefisso. |
| 7. Quattro V100 e server | Portare su GPU le operazioni verificate, distribuire i pesi considerando le coppie NVLink e aggiungere lo streaming HTTP. Integrare il loader GGUF per l’avvio da un singolo file. | Confrontare l’output GPU con la baseline CPU. Misurare separatamente latenza al primo token, token/s in decode e VRAM per GPU. |
