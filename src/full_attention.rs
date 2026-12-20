//! Full attention block of a decoder layer (layers 3, 7, ..., 39): grouped
//! query attention (GQA) with partial RoPE, an output gate and a KV cache.
//!
//! Reference: Qwen4MoeTextAttention. The QSA indexer (`self_attn.indexer.*`)
//! is NOT implemented: up to INDEXER_BUDGET tokens it selects all of them, so
//! the plain causal attention below gives the same result (see todo.md).
//!
//!   mixed ─ project(q_proj) ─► 16 × [query_h | gate_h], each half 256 wide
//!   query_h ─ q_norm ─ RoPE ─► query_rope        (16 heads)
//!   mixed ─ project(k_proj) ─ k_norm ─ RoPE ─► key_rope   (2 KV heads)
//!   mixed ─ project(v_proj) ─► value                       (2 KV heads)
//!   key_rope, value ─► KV cache (FullAttentionState)
//!   query_rope, cache ─ attend_head (per head) ─► core_attn_out
//!   core_attn_out ⊙ sigmoid(gate) ─ project(o_proj) ─► attn_out
//!
//! `FullAttentionState` (the KV cache) lives here: it is the memory of this block.

use crate::config::{
    ATTN_HEADS, ATTN_HEAD_DIM, INDEXER_BUDGET, KV_HEADS, RMS_NORM_EPS, ROPE_THETA, ROTARY_DIM,
    WIDTH,
};
use crate::ops::{group_rms_norm, project, sigmoid, softmax};
use crate::weights::WeightSource;
use crate::Result;

const Q_DIM: usize = ATTN_HEADS * ATTN_HEAD_DIM; // 4096
const KV_DIM: usize = KV_HEADS * ATTN_HEAD_DIM; // 512
/// Query heads that share one KV head (grouped query attention): 16 / 2.
const GROUP: usize = ATTN_HEADS / KV_HEADS;

/// All the weights of one full attention block.
pub struct FullAttentionWeights {
    pub q_proj: Vec<f32>, // [ATTN_HEADS × 2 × ATTN_HEAD_DIM, WIDTH]: per head, query then gate
    pub k_proj: Vec<f32>, // [KV_DIM, WIDTH]
    pub v_proj: Vec<f32>, // [KV_DIM, WIDTH]
    pub q_norm: Vec<f32>, // [ATTN_HEAD_DIM], shared by all the query heads
    pub k_norm: Vec<f32>, // [ATTN_HEAD_DIM], shared by all the KV heads
    pub o_proj: Vec<f32>, // [WIDTH, Q_DIM]
}

impl FullAttentionWeights {
    /// `layer_prefix` is the tensor name prefix of the layer, ending with a dot.
    /// The indexer tensors (`self_attn.indexer.*`) are deliberately not read.
    pub fn load(src: &mut WeightSource, layer_prefix: &str) -> Result<Self> {
        let prefix = format!("{layer_prefix}self_attn.");
        Ok(Self {
            q_proj: src.tensor(&format!("{prefix}q_proj.weight"), &[2 * Q_DIM, WIDTH])?,
            k_proj: src.tensor(&format!("{prefix}k_proj.weight"), &[KV_DIM, WIDTH])?,
            v_proj: src.tensor(&format!("{prefix}v_proj.weight"), &[KV_DIM, WIDTH])?,
            q_norm: src.tensor(&format!("{prefix}q_norm.weight"), &[ATTN_HEAD_DIM])?,
            k_norm: src.tensor(&format!("{prefix}k_norm.weight"), &[ATTN_HEAD_DIM])?,
            o_proj: src.tensor(&format!("{prefix}o_proj.weight"), &[WIDTH, Q_DIM])?,
        })
    }
}

/// The KV cache of one layer: the keys (after RoPE) and the values of all the
/// tokens seen so far, one entry per position, each [KV_HEADS × ATTN_HEAD_DIM].
#[derive(Default)]
pub struct FullAttentionState {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl FullAttentionState {
    /// How many tokens are cached, which is also the position of the next one.
    pub fn len(&self) -> usize {
        self.keys.len()
    }
}

/// The cos and sin of the RoPE rotation angles at `position`, one per pair of
/// rotated dimensions: [ROTARY_DIM / 2] each.
///
/// Angle j is `position × θ^(-2j/ROTARY_DIM)`. The computation follows torch
/// step by step, in f32 (Qwen4MoeTextRotaryEmbedding): inv_freq = 1 / (θ ^
/// (2j / 64)), then freqs = position × inv_freq, then cos and sin. Using the
/// same f32 steps (and not f64) keeps the angles as close as possible to the
/// oracle ones, which matters at high positions where a rounding error of the
/// frequency is multiplied by the position.
pub fn rope_angles(position: usize) -> (Vec<f32>, Vec<f32>) {
    (0..ROTARY_DIM / 2)
        .map(|j| {
            let inv_freq = 1.0 / ROPE_THETA.powf((2 * j) as f32 / ROTARY_DIM as f32);
            let angle = position as f32 * inv_freq;
            (angle.cos(), angle.sin())
        })
        .unzip()
}

/// Partial RoPE on one head: the first ROTARY_DIM components are rotated in
/// the pairs (j, j + ROTARY_DIM/2), the others are left untouched. For each
/// pair (a, b) = (x[j], x[j + 32]) with angle θ:
///   x[j]      = a·cos θ − b·sin θ
///   x[j + 32] = b·cos θ + a·sin θ
/// It is a rotation of the (a, b) plane, so it preserves the norm.
pub fn apply_rope(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = ROTARY_DIM / 2;
    assert_eq!(head.len(), ATTN_HEAD_DIM);
    assert_eq!((cos.len(), sin.len()), (half, half));
    for j in 0..half {
        let (a, b) = (head[j], head[j + half]);
        head[j] = a * cos[j] - b * sin[j];
        head[j + half] = b * cos[j] + a * sin[j];
    }
}

/// Applies RoPE at `position` to every head of `heads` (heads are consecutive
/// blocks of ATTN_HEAD_DIM components).
fn rope_heads(heads: &[f32], position: usize) -> Vec<f32> {
    let (cos, sin) = rope_angles(position);
    let mut rotated = heads.to_vec();
    for head in rotated.chunks_exact_mut(ATTN_HEAD_DIM) {
        apply_rope(head, &cos, &sin);
    }
    rotated
}

/// Attention of one query head over the cached tokens. `query` is the rotated
/// head [ATTN_HEAD_DIM]; `keys` and `values` are the cache (one entry per
/// token up to and including the current one), of which the head `kv_head` is
/// read. Returns the softmax weights (one per cached token) and the output
/// Σ weight_i · value_i [ATTN_HEAD_DIM].
///
/// score_i = query · key_i / sqrt(ATTN_HEAD_DIM). There is no mask: the cache
/// holds only the past, so "causal" is automatic.
pub fn attend_head(
    query: &[f32],
    keys: &[Vec<f32>],
    values: &[Vec<f32>],
    kv_head: usize,
) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(keys.len(), values.len());
    let range = kv_head * ATTN_HEAD_DIM..(kv_head + 1) * ATTN_HEAD_DIM;
    let scale = 1.0 / (ATTN_HEAD_DIM as f32).sqrt();
    let scores: Vec<f32> = keys
        .iter()
        .map(|key| {
            key[range.clone()]
                .iter()
                .zip(query)
                .map(|(k, q)| k * q)
                .sum::<f32>()
                * scale
        })
        .collect();
    let weights = softmax(&scores);
    let mut out = vec![0.0; ATTN_HEAD_DIM];
    for (weight, value) in weights.iter().zip(values) {
        for (o, v) in out.iter_mut().zip(&value[range.clone()]) {
            *o += weight * v;
        }
    }
    (weights, out)
}

/// Everything the full attention block computes for one token. The names are
/// those of the oracle golden file.
pub struct FullAttentionOutputs {
    pub q_proj_query: Vec<f32>, // [Q_DIM], first half of each q_proj head, before q_norm
    pub gate: Vec<f32>,         // [Q_DIM], second halves; sigmoid(gate) scales the output
    pub query: Vec<f32>,        // [Q_DIM], after q_norm, before RoPE
    pub key: Vec<f32>,          // [KV_DIM], after k_norm, before RoPE
    pub value: Vec<f32>,        // [KV_DIM]
    pub query_rope: Vec<f32>,   // [Q_DIM], after RoPE
    pub key_rope: Vec<f32>,     // [KV_DIM], after RoPE (what the cache stores)
    pub attn_weights: Vec<Vec<f32>>, // [ATTN_HEADS][position + 1], softmax probabilities
    pub core_attn_out: Vec<f32>, // [Q_DIM], the heads' outputs, before the gate
    pub gated: Vec<f32>,        // [Q_DIM], core_attn_out · sigmoid(gate): input of o_proj
    pub attn_out: Vec<f32>,     // [WIDTH]
}

/// The whole block for one token: `mixed` (the hyper connection output) in,
/// `attn_out` and the intermediate results out. Appends the token to `state`.
///
/// Fails, without touching `state`, when the sequence would exceed the
/// indexer budget: beyond it the reference selects a subset of the tokens,
/// and that selection is not implemented.
pub fn full_attention_step(
    weights: &FullAttentionWeights,
    mixed: &[f32],
    state: &mut FullAttentionState,
) -> Result<FullAttentionOutputs> {
    let position = state.len();
    if position >= INDEXER_BUDGET {
        return Err(format!(
            "position {position}: full attention supports at most {INDEXER_BUDGET} tokens, \
             beyond that the QSA indexer would select a subset of the past and it is not \
             implemented (see todo.md)"
        )
        .into());
    }

    // q_proj gives, per head, 256 query components then 256 gate components.
    let projected = project(&weights.q_proj, mixed);
    let mut q_proj_query = Vec::with_capacity(Q_DIM);
    let mut gate = Vec::with_capacity(Q_DIM);
    for head in projected.chunks_exact(2 * ATTN_HEAD_DIM) {
        let (query, head_gate) = head.split_at(ATTN_HEAD_DIM);
        q_proj_query.extend_from_slice(query);
        gate.extend_from_slice(head_gate);
    }

    // q_norm / k_norm are RMS norms of each head on its own (weight 1 + w).
    let norm_heads = |x: &[f32], weight: &[f32]| -> Vec<f32> {
        x.chunks_exact(ATTN_HEAD_DIM)
            .flat_map(|head| group_rms_norm(head, weight, ATTN_HEAD_DIM, RMS_NORM_EPS))
            .collect()
    };
    let query = norm_heads(&q_proj_query, &weights.q_norm);
    let key = norm_heads(&project(&weights.k_proj, mixed), &weights.k_norm);
    let value = project(&weights.v_proj, mixed);

    let query_rope = rope_heads(&query, position);
    let key_rope = rope_heads(&key, position);

    state.keys.push(key_rope.clone());
    state.values.push(value.clone());

    let mut attn_weights = Vec::with_capacity(ATTN_HEADS);
    let mut core_attn_out = Vec::with_capacity(Q_DIM);
    for (h, head) in query_rope.chunks_exact(ATTN_HEAD_DIM).enumerate() {
        let (head_weights, head_out) = attend_head(head, &state.keys, &state.values, h / GROUP);
        attn_weights.push(head_weights);
        core_attn_out.extend(head_out);
    }

    let gated: Vec<f32> = core_attn_out
        .iter()
        .zip(&gate)
        .map(|(o, g)| o * sigmoid(*g))
        .collect();
    let attn_out = project(&weights.o_proj, &gated);

    Ok(FullAttentionOutputs {
        q_proj_query,
        gate,
        query,
        key,
        value,
        query_rope,
        key_rope,
        attn_weights,
        core_attn_out,
        gated,
        attn_out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::close;

    /// A head with the components -1, -0.99, -0.98, ... (not symmetric, so a wrong
    /// pairing of dimensions would show up).
    fn ramp() -> Vec<f32> {
        (0..ATTN_HEAD_DIM).map(|i| i as f32 * 0.01 - 1.0).collect()
    }

    #[test]
    fn rope_at_position_zero_is_the_identity() {
        let (cos, sin) = rope_angles(0);
        assert!(cos.iter().all(|c| *c == 1.0) && sin.iter().all(|s| *s == 0.0));
        let mut head = ramp();
        apply_rope(&mut head, &cos, &sin);
        assert_eq!(head, ramp());
    }

    #[test]
    fn rope_on_a_hand_checked_value() {
        // Position 1, pair j = 0: the frequency is θ^0 = 1 rad, so (a, b) =
        // (1, 0) rotates to (cos 1, sin 1). Pair j = 1 has (a, b) = (0, 2):
        // x[1] = -2 sin θ1, x[33] = 2 cos θ1 with θ1 = 1e7^(-2/64) rad.
        let mut head = vec![0.0; ATTN_HEAD_DIM];
        head[0] = 1.0;
        head[33] = 2.0;
        head[100] = 7.0; // beyond the 64 rotated dimensions
        let (cos, sin) = rope_angles(1);
        apply_rope(&mut head, &cos, &sin);
        let theta1 = (1e7_f64).powf(-2.0 / 64.0);
        assert!((head[0] - 1.0_f32.cos()).abs() < 1e-6);
        assert!((head[32] - 1.0_f32.sin()).abs() < 1e-6);
        assert!((head[1] as f64 + 2.0 * theta1.sin()).abs() < 1e-6);
        assert!((head[33] as f64 - 2.0 * theta1.cos()).abs() < 1e-6);
        assert_eq!(head[100], 7.0);
    }

    #[test]
    fn rope_preserves_the_norm_and_the_unrotated_dimensions() {
        let norm = |x: &[f32]| x.iter().map(|v| v * v).sum::<f32>().sqrt();
        for position in [1, 5, 1000, 2047] {
            let (cos, sin) = rope_angles(position);
            let mut head = ramp();
            apply_rope(&mut head, &cos, &sin);
            assert!(
                (norm(&head) - norm(&ramp())).abs() < 1e-4,
                "position {position}"
            );
            assert_eq!(head[ROTARY_DIM..], ramp()[ROTARY_DIM..]);
            assert_ne!(head[..ROTARY_DIM], ramp()[..ROTARY_DIM]);
        }
    }

    /// A cache of `n` entries whose KV head 1 holds `fill(i)` in every
    /// component and whose KV head 0 holds zeros.
    fn cache(n: usize, fill: impl Fn(usize) -> f32) -> Vec<Vec<f32>> {
        (0..n)
            .map(|i| [vec![0.0; ATTN_HEAD_DIM], vec![fill(i); ATTN_HEAD_DIM]].concat())
            .collect()
    }

    #[test]
    fn one_key_gets_weight_one_and_the_output_is_its_value() {
        let keys = cache(1, |_| 0.3);
        let values = cache(1, |_| 5.0);
        let (weights, out) = attend_head(&ramp(), &keys, &values, 1);
        assert_eq!(weights, [1.0]);
        assert!(close(&out, &[5.0; ATTN_HEAD_DIM]));
    }

    #[test]
    fn equal_scores_average_the_values_and_the_scores_are_scaled() {
        // Zero query: all the scores are 0, so the weights are 1/3 each and
        // the output is the mean of the values 3, 6, 9.
        let keys = cache(3, |i| i as f32);
        let values = cache(3, |i| 3.0 * (i + 1) as f32);
        let (weights, out) = attend_head(&[0.0; ATTN_HEAD_DIM], &keys, &values, 1);
        assert!(close(&weights, &[1.0 / 3.0; 3]));
        assert!(close(&out, &[6.0; ATTN_HEAD_DIM]));
        // Query 1 on every component, keys 0 and 16/256 on every component:
        // dot products 0 and 16, divided by sqrt(256) = 16: scores [0, 1].
        let keys = cache(2, |i| 16.0 / ATTN_HEAD_DIM as f32 * i as f32);
        let (weights, _) = attend_head(&[1.0; ATTN_HEAD_DIM], &keys, &keys, 1);
        let e = 1.0_f32.exp();
        assert!(close(&weights, &[1.0 / (1.0 + e), e / (1.0 + e)]));
    }

    #[test]
    fn positions_beyond_the_indexer_budget_are_refused() {
        let weights = FullAttentionWeights {
            q_proj: vec![0.0; 2 * Q_DIM * WIDTH],
            k_proj: vec![0.0; KV_DIM * WIDTH],
            v_proj: vec![0.0; KV_DIM * WIDTH],
            q_norm: vec![0.0; ATTN_HEAD_DIM],
            k_norm: vec![0.0; ATTN_HEAD_DIM],
            o_proj: vec![0.0; WIDTH * Q_DIM],
        };
        let mut state = FullAttentionState {
            keys: vec![Vec::new(); INDEXER_BUDGET],
            values: vec![Vec::new(); INDEXER_BUDGET],
        };
        let error = full_attention_step(&weights, &[0.0; WIDTH], &mut state)
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("QSA indexer") && error.contains("todo.md"),
            "{error}"
        );
        assert_eq!(state.len(), INDEXER_BUDGET, "the state is untouched");
        // The last position inside the budget is accepted.
        state.keys.pop();
        state.values.pop();
        state.keys.iter_mut().for_each(|k| *k = vec![0.0; KV_DIM]);
        state.values.iter_mut().for_each(|v| *v = vec![0.0; KV_DIM]);
        let out = full_attention_step(&weights, &[0.0; WIDTH], &mut state).unwrap();
        assert_eq!(out.attn_weights[0].len(), INDEXER_BUDGET);
    }
}
