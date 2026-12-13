//! PLE block (per-layer embeddings) of a decoder layer: hashed n-gram
//! features injected into the four residual streams.
//!
//! Reference: Qwen4MoeTextNGramEmbedding and Qwen4MoeTextPLELayer; the decoder
//! layer ADDS the PLE output to the streams before the attention hyper
//! connection.
//!
//!   last 3 tokens ─ ngram_rows (hash) ─► 16 global rows ─ shard_location ─► 16 reads of [128]
//!   16 rows concatenated ─► embedding [2048]
//!   embedding ─ key_proj, norm_key ─► key [4 × 2048];  value_proj ─► value [2048]
//!   streams ─ norm_query ─► query [4 × 2048]
//!   key · query / sqrt(2048) ─ signed_sqrt_gate ─► gate [4]
//!   gate[s] · value ─► gated [4 × 2048] ─ norm_conv ─► conv_input
//!   conv_input ─ dilated_conv_step + SiLU (PleState history) ─► conv
//!   gated + conv ─► out;  streams + out ─► streams
//!
//! `PleState` (the last two token ids and the history of `conv_input`) lives
//! here: it is the recurrent state of this block.
//!
//! The hash table has 160 million rows and 41 GB: it is never loaded, only the
//! 16 rows a token needs are read, through `WeightSource::slice`, from the
//! `ngram_embedding.shard_N.weight` tensors of the checkpoint.

use crate::config::{
    EOS_TOKEN, HEADS_PER_NGRAM, NGRAM_SIZE, NGRAM_VOCAB_DIVISOR, PLE_CONV_DILATION,
    PLE_CONV_KERNEL, RMS_NORM_EPS, SPLIT_NGRAM_PARTS, STREAMS, WIDTH,
};
use crate::ops::{group_rms_norm, project, sigmoid, silu};
use crate::weights::WeightSource;
use crate::Result;
use std::collections::VecDeque;

const HEADS: usize = (NGRAM_SIZE - 1) * HEADS_PER_NGRAM; // 16 hash heads: bigrams, then trigrams
const ROW_DIM: usize = WIDTH / HEADS; // 128 values per table row (ple_embed_dim / heads)
const CONV_CHANNELS: usize = STREAMS * WIDTH;
/// Past inputs the dilated convolution needs: (kernel - 1) · dilation = 9.
const CONV_HISTORY: usize = (PLE_CONV_KERNEL - 1) * PLE_CONV_DILATION;
const GATE_FLOOR: f32 = 1e-6; // clamp_min of |g| before the square root

/// Weights of the PLE block, except the n-gram table (read on demand).
pub struct PleWeights {
    multipliers: Vec<i64>,  // [NGRAM_SIZE] layer_multipliers
    head_sizes: Vec<i64>,   // [HEADS] ngram_heads_vocab_sizes
    head_offsets: Vec<i64>, // [HEADS] ngram_heads_offsets
    rows_per_shard: usize,  // rows of each ngram_embedding.shard_N.weight
    table_prefix: String,   // shard tensor name without "{N}.weight"
    key_proj: Vec<f32>,     // [CONV_CHANNELS, WIDTH]
    value_proj: Vec<f32>,   // [WIDTH, WIDTH]
    norm_key: Vec<f32>,     // [CONV_CHANNELS]
    norm_query: Vec<f32>,   // [CONV_CHANNELS]
    norm_conv: Vec<f32>,    // [CONV_CHANNELS]
    conv: Vec<f32>,         // [CONV_CHANNELS, 1, PLE_CONV_KERNEL]
}

impl PleWeights {
    /// `layer_prefix` is the tensor name prefix of the layer, ending with a dot.
    pub fn load(src: &mut WeightSource, layer_prefix: &str) -> Result<Self> {
        let prefix = format!("{layer_prefix}ple.");
        let table = format!("{prefix}ple_embedding.");
        let head_sizes = src.tensor_i64(&format!("{table}ngram_heads_vocab_sizes"), &[HEADS])?;
        Ok(Self {
            multipliers: src.tensor_i64(&format!("{table}layer_multipliers"), &[NGRAM_SIZE])?,
            head_offsets: src.tensor_i64(&format!("{table}ngram_heads_offsets"), &[HEADS])?,
            rows_per_shard: rows_per_shard(&head_sizes)?,
            head_sizes,
            table_prefix: format!("{table}ngram_embedding.shard_"),
            key_proj: src.tensor(&format!("{prefix}key_proj.weight"), &[CONV_CHANNELS, WIDTH])?,
            value_proj: src.tensor(&format!("{prefix}value_proj.weight"), &[WIDTH, WIDTH])?,
            norm_key: src.tensor(&format!("{prefix}norm_key.weight"), &[CONV_CHANNELS])?,
            norm_query: src.tensor(&format!("{prefix}norm_query.weight"), &[CONV_CHANNELS])?,
            norm_conv: src.tensor(&format!("{prefix}norm_conv.weight"), &[CONV_CHANNELS])?,
            conv: src.tensor(
                &format!("{prefix}conv1d.weight"),
                &[CONV_CHANNELS, 1, PLE_CONV_KERNEL],
            )?,
        })
    }

    /// Name of the checkpoint tensor that holds shard `shard` of the table.
    fn shard_name(&self, shard: usize) -> String {
        format!("{}{shard}.weight", self.table_prefix)
    }
}

/// Rows of each of the SPLIT_NGRAM_PARTS shard tensors of the table. The
/// table (nn.Embedding) has the sum of the head sizes rounded up to a multiple
/// of NGRAM_VOCAB_DIVISOR rows (`padded_vocab_size`) and the checkpoint splits
/// it in equal parts. For the real sizes: 160 003 584 / 128 = 1 250 028.
pub fn rows_per_shard(head_sizes: &[i64]) -> Result<usize> {
    let total: i64 = head_sizes.iter().sum();
    let padded = usize::try_from(total)?.div_ceil(NGRAM_VOCAB_DIVISOR) * NGRAM_VOCAB_DIVISOR;
    if padded % SPLIT_NGRAM_PARTS != 0 {
        return Err(format!(
            "padded table of {padded} rows does not split in {SPLIT_NGRAM_PARTS} parts"
        )
        .into());
    }
    Ok(padded / SPLIT_NGRAM_PARTS)
}

/// Where a global table row lives: the shards are concatenated along
/// dimension 0 in numeric order, so row `r` is row `r % rows_per_shard` of
/// shard `r / rows_per_shard`. Returns (shard, local row).
pub fn shard_location(row: usize, rows_per_shard: usize) -> (usize, usize) {
    (row / rows_per_shard, row % rows_per_shard)
}

/// The three token ids an n-gram hash looks at, for a token of the sequence.
///
/// Reference: `_shift_right_ignore_eos`. The two previous tokens count only
/// if they belong to the same segment as the current one; a segment starts at
/// the beginning of the sequence and right after every EOS token. Missing
/// tokens read as EOS. So after an EOS the context restarts.
///
/// `PleState` keeps the two previous tokens already in that form.
fn push_token(previous: &mut [i64; 2], token: i64) -> [i64; 3] {
    let context = [token, previous[0], previous[1]];
    *previous = if token == EOS_TOKEN {
        [EOS_TOKEN; 2]
    } else {
        [token, previous[0]]
    };
    context
}

/// Hash table rows of one token. `context` = [current, previous, two back].
///
///   h2 = (t0 · m0) XOR (t1 · m1)     heads 0 .. heads/2   (bigrams)
///   h3 = h2 XOR (t2 · m2)            heads heads/2 ..     (trigrams)
///   row[h] = offsets[h] + hash mod sizes[h]
///
/// `multipliers` has NGRAM_SIZE entries; `sizes` and `offsets` one per head,
/// half of them for bigrams and half for trigrams. The products fit in i64
/// by construction of the multipliers (at most i64::MAX / vocab_size), but
/// they are checked anyway. Returns global rows, to be located with
/// `shard_location`.
pub fn ngram_rows(
    context: [i64; 3],
    multipliers: &[i64],
    sizes: &[i64],
    offsets: &[i64],
) -> Result<Vec<i64>> {
    if multipliers.len() != NGRAM_SIZE || sizes.len() != offsets.len() || sizes.len() % 2 != 0 {
        return Err("inconsistent n-gram hash tables".into());
    }
    let mut products = [0_i64; 3];
    for i in 0..NGRAM_SIZE {
        products[i] = context[i]
            .checked_mul(multipliers[i])
            .ok_or("n-gram hash overflows i64")?;
    }
    let bigram = products[0] ^ products[1];
    let trigram = bigram ^ products[2];
    let per_order = sizes.len() / 2;
    Ok((0..sizes.len())
        .map(|head| {
            let hash = if head < per_order { bigram } else { trigram };
            offsets[head] + hash.rem_euclid(sizes[head])
        })
        .collect())
}

/// The gate before the sigmoid: g → sign(g) · sqrt(max(|g|, 1e-6)).
/// Zero stays zero (sign 0), as in the reference `gate.abs().clamp_min(1e-6).sqrt() * gate.sign()`:
/// note that `f32::signum(0.0)` is 1, so the zero case is explicit.
pub fn signed_sqrt(g: f32) -> f32 {
    if g == 0.0 {
        return 0.0;
    }
    g.signum() * g.abs().max(GATE_FLOOR).sqrt()
}

/// The PLE gate of one stream: sigmoid(signed_sqrt(g)), in (0, 1).
pub fn signed_sqrt_gate(g: f32) -> f32 {
    sigmoid(signed_sqrt(g))
}

/// Depthwise causal convolution with dilation, one step, WITHOUT activation.
/// `weights` is [channels, kernel]. Taps, as in `F.conv1d(padding =
/// (kernel - 1) · dilation, dilation)` cut to the first `seq` outputs (the
/// fallback `causal_conv1d_fn` of transformers): the padded input is
/// `p[i] = x[i - (kernel - 1) · dilation]` and `out[t] = Σ_j w[j] · p[t + j · dilation]`, so
///
///   out[t] = w[kernel-1] · x[t] + w[kernel-2] · x[t - d] + ... + w[0] · x[t - (kernel-1) · d]
///
/// with x[negative] = 0. For kernel 4 and dilation 3: w[3]·x[t] + w[2]·x[t-3] +
/// w[1]·x[t-6] + w[0]·x[t-9]. `history` holds the last (kernel - 1) · dilation
/// inputs, oldest first, and is updated.
pub fn dilated_conv_step(
    input: &[f32],
    weights: &[f32],
    kernel: usize,
    dilation: usize,
    history: &mut VecDeque<Vec<f32>>,
) -> Vec<f32> {
    assert_eq!(weights.len(), input.len() * kernel);
    let keep = (kernel - 1) * dilation;
    let mut output = Vec::with_capacity(input.len());
    for (channel, taps) in weights.chunks_exact(kernel).enumerate() {
        let mut z = input[channel] * taps[kernel - 1];
        for (back, tap) in taps[..kernel - 1].iter().rev().enumerate() {
            // x[t - (back + 1) · dilation] is `lag` positions before the newest history entry.
            let lag = (back + 1) * dilation;
            if lag <= history.len() {
                z += history[history.len() - lag][channel] * tap;
            }
        }
        output.push(z);
    }
    if history.len() == keep {
        history.pop_front();
    }
    history.push_back(input.to_vec());
    output
}

/// What the PLE block remembers between the tokens of one sequence.
pub struct PleState {
    previous: [i64; 2], // the two previous tokens (EOS when absent), see push_token
    history: VecDeque<Vec<f32>>, // last CONV_HISTORY conv inputs, oldest first
}

impl Default for PleState {
    fn default() -> Self {
        Self {
            previous: [EOS_TOKEN; 2],
            history: VecDeque::with_capacity(CONV_HISTORY),
        }
    }
}

/// Everything the PLE block computes for one token.
pub struct PleOutputs {
    pub ngram_rows: Vec<i64>, // [HEADS], global rows of the table
    pub embedding: Vec<f32>,  // [WIDTH], the 16 rows concatenated
    pub key_proj: Vec<f32>,   // [STREAMS × WIDTH], before norm_key
    pub key: Vec<f32>,        // [STREAMS × WIDTH], after norm_key
    pub value: Vec<f32>,      // [WIDTH]
    pub query: Vec<f32>,      // [STREAMS × WIDTH], norm_query of the streams
    pub gate: Vec<f32>,       // [STREAMS], sigmoid of the signed square root
    pub conv_input: Vec<f32>, // [STREAMS × WIDTH], norm_conv of the gated value
    pub conv: Vec<f32>,       // [STREAMS × WIDTH], dilated convolution + SiLU
    pub out: Vec<f32>,        // [STREAMS × WIDTH], gated value + conv
    pub streams: Vec<f32>,    // [STREAMS × WIDTH], the input streams + out
}

/// Runs the PLE block for one token on its current `streams`. `src` provides
/// the 16 table rows; `state` carries the previous tokens and conv inputs.
pub fn ple_step(
    w: &PleWeights,
    src: &mut WeightSource,
    token: usize,
    streams: &[f32],
    state: &mut PleState,
) -> Result<PleOutputs> {
    assert_eq!(streams.len(), CONV_CHANNELS);
    let context = push_token(&mut state.previous, i64::try_from(token)?);
    let ngram_rows = ngram_rows(context, &w.multipliers, &w.head_sizes, &w.head_offsets)?;
    let mut embedding = Vec::with_capacity(WIDTH);
    for &row in &ngram_rows {
        let (shard, local) = shard_location(usize::try_from(row)?, w.rows_per_shard);
        embedding.extend(src.slice(&w.shard_name(shard), local, &[ROW_DIM])?);
    }

    let key_proj = project(&w.key_proj, &embedding);
    let key = group_rms_norm(&key_proj, &w.norm_key, WIDTH, RMS_NORM_EPS);
    let value = project(&w.value_proj, &embedding);
    let query = group_rms_norm(streams, &w.norm_query, WIDTH, RMS_NORM_EPS);

    let scale = (WIDTH as f32).sqrt();
    let gate: Vec<f32> = key
        .chunks_exact(WIDTH)
        .zip(query.chunks_exact(WIDTH))
        .map(|(k, q)| signed_sqrt_gate(k.iter().zip(q).map(|(k, q)| k * q).sum::<f32>() / scale))
        .collect();
    let mut gated = Vec::with_capacity(CONV_CHANNELS);
    for g in &gate {
        gated.extend(value.iter().map(|v| g * v));
    }

    let conv_input = group_rms_norm(&gated, &w.norm_conv, WIDTH, RMS_NORM_EPS);
    let mut conv = dilated_conv_step(
        &conv_input,
        &w.conv,
        PLE_CONV_KERNEL,
        PLE_CONV_DILATION,
        &mut state.history,
    );
    for v in &mut conv {
        *v = silu(*v);
    }
    let out: Vec<f32> = gated.iter().zip(&conv).map(|(g, c)| g + c).collect();
    let streams = streams.iter().zip(&out).map(|(s, o)| s + o).collect();
    Ok(PleOutputs {
        ngram_rows,
        embedding,
        key_proj,
        key,
        value,
        query,
        gate,
        conv_input,
        conv,
        out,
        streams,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_rows_on_hand_checked_numbers() {
        // m = [3, 5, 7], tokens 10, 20, 30:
        //   products 30, 100, 210
        //   bigram  30 ^ 100 = 0011110 ^ 1100100 = 1111010 = 122
        //   trigram 122 ^ 210 = 01111010 ^ 11010010 = 10101000 = 168
        // Four heads (two per order), sizes [11, 13, 17, 19], offsets
        // [0, 11, 24, 41]:
        //   122 mod 11 = 1  (121 = 11 · 11)  -> 0 + 1 = 1
        //   122 mod 13 = 5  (117 = 13 · 9)   -> 11 + 5 = 16
        //   168 mod 17 = 15 (153 = 17 · 9)   -> 24 + 15 = 39
        //   168 mod 19 = 16 (152 = 19 · 8)   -> 41 + 16 = 57
        let rows = ngram_rows(
            [10, 20, 30],
            &[3, 5, 7],
            &[11, 13, 17, 19],
            &[0, 11, 24, 41],
        )
        .unwrap();
        assert_eq!(rows, [1, 16, 39, 57]);
        // An overflowing product is an error, not a wrap-around.
        assert!(ngram_rows([1 << 40, 0, 0], &[1 << 40, 1, 1], &[2, 2], &[0, 2]).is_err());
    }

    #[test]
    fn context_pads_with_eos_and_restarts_after_eos() {
        const E: i64 = EOS_TOKEN;
        // Sequence 5, 6, EOS, 8, 9, 10: contexts (current, previous, two back).
        //   5   : start of the sequence                -> (5, E, E)
        //   6   : one token in the segment             -> (6, 5, E)
        //   EOS : two tokens in the segment            -> (E, 6, 5)
        //   8   : right after EOS, nothing before it   -> (8, E, E)
        //   9   : one token in the new segment         -> (9, 8, E)
        //   10  : two tokens in the new segment        -> (10, 9, 8)
        let mut previous = [E; 2];
        let contexts: Vec<[i64; 3]> = [5, 6, E, 8, 9, 10]
            .into_iter()
            .map(|t| push_token(&mut previous, t))
            .collect();
        assert_eq!(
            contexts,
            [
                [5, E, E],
                [6, 5, E],
                [E, 6, 5],
                [8, E, E],
                [9, 8, E],
                [10, 9, 8]
            ]
        );
    }

    #[test]
    fn global_rows_map_to_shards() {
        // 128 shards of 1 250 028 rows: 160 003 584 rows in total.
        let n = 1_250_028;
        assert_eq!(shard_location(0, n), (0, 0));
        assert_eq!(shard_location(n - 1, n), (0, n - 1));
        assert_eq!(shard_location(n, n), (1, 0));
        // 2 · 1 250 028 = 2 500 056, so 2 500 060 is row 4 of shard 2.
        assert_eq!(shard_location(2_500_060, n), (2, 4));
        assert_eq!(shard_location(160_003_583, n), (127, n - 1));
        // The shard size comes from the head sizes: the sum is padded to a
        // multiple of 512 and split in 128. 1000 -> 1024 -> 8 rows.
        assert_eq!(rows_per_shard(&[600, 400]).unwrap(), 8);
        assert_eq!(rows_per_shard(&[1024]).unwrap(), 8); // already a multiple
        assert_eq!(rows_per_shard(&[1025]).unwrap(), 12); // 1025 -> 1536 = 3 · 512, / 128
    }

    #[test]
    fn gate_uses_the_signed_square_root() {
        // g = 0: sign 0, so 0 and sigmoid(0) = 0.5 (not sigmoid(sqrt(1e-6))).
        assert_eq!(signed_sqrt(0.0), 0.0);
        assert_eq!(signed_sqrt_gate(0.0), 0.5);
        // g = 4: sqrt(4) = 2. g = -4: -2.
        assert_eq!(signed_sqrt(4.0), 2.0);
        assert_eq!(signed_sqrt(-4.0), -2.0);
        // sigmoid(2) = 1 / (1 + e^-2) = 0.880797; sigmoid(-2) = 1 - sigmoid(2).
        assert!((signed_sqrt_gate(4.0) - 0.880_797_1).abs() < 1e-6);
        assert!((signed_sqrt_gate(-4.0) - 0.119_202_92).abs() < 1e-6);
        // |g| below 1e-6 is raised to 1e-6: sqrt = 1e-3, either sign.
        assert!((signed_sqrt(1e-9) - 1e-3).abs() < 1e-9);
        assert!((signed_sqrt(-1e-9) + 1e-3).abs() < 1e-9);
    }

    #[test]
    fn dilated_convolution_uses_all_four_taps() {
        // Two channels over 12 positions, kernel 4, dilation 3.
        // Channel 0: weights [1, 10, 100, 1000], input x[t] = t + 1:
        //   out[t] = 1000·x[t] + 100·x[t-3] + 10·x[t-6] + 1·x[t-9] (missing = 0)
        //   t=0:  1000·1                         = 1000
        //   t=2:  1000·3                         = 3000   (t-3 < 0)
        //   t=3:  1000·4 + 100·1                 = 4100
        //   t=5:  1000·6 + 100·3                 = 6300
        //   t=6:  1000·7 + 100·4 + 10·1          = 7410
        //   t=8:  1000·9 + 100·6 + 10·3          = 9630   (t-9 < 0)
        //   t=9:  1000·10 + 100·7 + 10·4 + 1·1   = 10741  (all four taps)
        //   t=11: 1000·12 + 100·9 + 10·6 + 1·3   = 12963
        // Channel 1: weights [0, 0, 1, 0] picks x[t-3] of its own input
        // 2·(t + 1): out[t] = 2·(t - 2) for t >= 3, else 0.
        let weights = [1.0, 10.0, 100.0, 1000.0, 0.0, 0.0, 1.0, 0.0];
        let mut history = VecDeque::new();
        let mut channel0 = Vec::new();
        let mut channel1 = Vec::new();
        for t in 0..12 {
            let x = (t + 1) as f32;
            let out = dilated_conv_step(&[x, 2.0 * x], &weights, 4, 3, &mut history);
            channel0.push(out[0]);
            channel1.push(out[1]);
            assert!(history.len() <= 9);
        }
        assert_eq!(history.len(), 9);
        for (t, expected) in [
            (0, 1000.0),
            (2, 3000.0),
            (3, 4100.0),
            (5, 6300.0),
            (6, 7410.0),
            (8, 9630.0),
            (9, 10741.0),
            (11, 12963.0),
        ] {
            assert_eq!(channel0[t], expected, "channel 0, t = {t}");
        }
        for t in 0..12 {
            let expected = if t >= 3 { 2.0 * (t as f32 - 2.0) } else { 0.0 };
            assert_eq!(channel1[t], expected, "channel 1, t = {t}");
        }
    }
}
