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
| stato (tappa 2) | `[32, 128, 128]` | uno per testa V | aggiornato a ogni token |

La testa V `h` usa la testa Q/K `h / 2` (divisione intera): le teste V 0 e 1
usano q₀ e k₀, le teste V 2 e 3 usano q₁ e k₁, e così via fino alle teste V 30 e
31 con q₁₅ e k₁₅.

## Anteprima della tappa 2: il prodotto esterno

`k ⊗ v` costruisce una matrice 128×128 dove la cella `(i, j)` vale `k[i]·v[j]`.
Sommarla alla memoria significa "associa questa chiave a questo valore".
Rileggerla con `Sᵀq` significa "dammi il valore associato a chiavi simili a
q", che è di nuovo un prodotto matrice-vettore. Schema concettuale per la testa
V `h`, con l'ordine esatto da verificare sul riferimento:

```
S_h ← decay[h] · S_h                          # dimentica
S_h ← S_h + beta[h] · k ⊗ (v_h − S_hᵀ k)      # scrivi (regola delta)
out_h = S_hᵀ q                                # leggi
```
