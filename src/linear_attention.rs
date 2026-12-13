//! Linear attention block (Gated DeltaNet) of a decoder layer.
//!
//! Reference: Qwen4MoeTextGatedDeltaNet (torch_recurrent_gated_delta_rule for
//! the delta rule, Qwen4MoeTextRMSNormGated for the output norm).
//!
//!   mixed ─ project + conv_step (QkvWeights) ─► Q, K, V
//!   mixed ─ delta_gates (GateWeights) ─► log_decay, decay, beta
//!   Q, K, V, gates ─ delta_rule_step (memory) ─► core_attn_out
//!   mixed ─ in_proj_z (OutputWeights) ─► z
//!   core_attn_out, z ─ gated_rms_norm, out_proj ─► attn_out
//!
//! `LinearAttentionState` (convolution history and delta rule memory) lives here: it
//! is the recurrent state of this block.

use crate::config::{RMS_NORM_EPS, WIDTH};
use crate::ops::{project, sigmoid, softplus};
use crate::weights::WeightSource;
use crate::Result;
use std::collections::VecDeque;

pub const HEAD_DIM: usize = 128; // linear_key_head_dim = linear_value_head_dim
const QK_DIM: usize = 16 * HEAD_DIM; // linear_num_key_heads × head_dim
pub(crate) const V_DIM: usize = 32 * HEAD_DIM; // linear_num_value_heads × head_dim
pub(crate) const V_HEADS: usize = 32; // linear_num_value_heads
const CONV_KERNEL: usize = 4; // linear_conv_kernel_dim
const QK_L2_EPS: f32 = 1e-6;
const GROUP: usize = 2; // V heads per Q/K head: 32 / 16

/// Weights of the Q/K/V branch: projection and per-channel causal convolution.
pub struct QkvWeights {
    pub projection: Vec<f32>, // [2·QK_DIM + V_DIM, WIDTH]
    pub conv: Vec<f32>,       // [2·QK_DIM + V_DIM, 1, CONV_KERNEL]
}

/// Weights of the Gated DeltaNet coefficients.
pub struct GateWeights {
    pub proj_a: Vec<f32>,  // [V_HEADS, WIDTH]
    pub proj_b: Vec<f32>,  // [V_HEADS, WIDTH]
    pub a_log: Vec<f32>,   // [V_HEADS]
    pub dt_bias: Vec<f32>, // [V_HEADS]
}

/// Weights that turn the delta rule output into the attention block output.
pub struct OutputWeights {
    pub proj_z: Vec<f32>,   // [V_DIM, WIDTH]
    pub norm: Vec<f32>,     // [HEAD_DIM], shared by all the heads
    pub out_proj: Vec<f32>, // [WIDTH, V_DIM]
}

/// All the weights of one linear attention block.
pub struct LinearAttentionWeights {
    pub qkv: QkvWeights,
    pub gates: GateWeights,
    pub output: OutputWeights,
}

impl LinearAttentionWeights {
    /// `layer_prefix` is the tensor name prefix of the layer, ending with a dot.
    pub fn load(src: &mut WeightSource, layer_prefix: &str) -> Result<Self> {
        let prefix = format!("{layer_prefix}linear_attn.");
        Ok(Self {
            qkv: QkvWeights::load(src, &prefix)?,
            gates: GateWeights::load(src, &prefix)?,
            output: OutputWeights::load(src, &prefix)?,
        })
    }
}

impl QkvWeights {
    pub fn load(src: &mut WeightSource, prefix: &str) -> Result<Self> {
        let channels = 2 * QK_DIM + V_DIM;
        Ok(Self {
            projection: src.tensor(&format!("{prefix}in_proj_qkv.weight"), &[channels, WIDTH])?,
            conv: src.tensor(
                &format!("{prefix}conv1d.weight"),
                &[channels, 1, CONV_KERNEL],
            )?,
        })
    }
}

impl OutputWeights {
    pub fn load(src: &mut WeightSource, prefix: &str) -> Result<Self> {
        Ok(Self {
            proj_z: src.tensor(&format!("{prefix}in_proj_z.weight"), &[V_DIM, WIDTH])?,
            norm: src.tensor(&format!("{prefix}norm.weight"), &[HEAD_DIM])?,
            out_proj: src.tensor(&format!("{prefix}out_proj.weight"), &[WIDTH, V_DIM])?,
        })
    }
}

impl GateWeights {
    pub fn load(src: &mut WeightSource, prefix: &str) -> Result<Self> {
        Ok(Self {
            proj_a: src.tensor(&format!("{prefix}in_proj_a.weight"), &[V_HEADS, WIDTH])?,
            proj_b: src.tensor(&format!("{prefix}in_proj_b.weight"), &[V_HEADS, WIDTH])?,
            a_log: src.tensor(&format!("{prefix}A_log"), &[V_HEADS])?,
            dt_bias: src.tensor(&format!("{prefix}dt_bias"), &[V_HEADS])?,
        })
    }
}

/// Reference: Qwen4MoeTextRMSNormGated with the sigmoid gate, for one head.
///   out = weight * x / sqrt(mean(x²) + eps) * sigmoid(gate)
/// Note `weight * x`, not `(1 + weight) * x` as in hc_norm.
pub fn gated_rms_norm(x: &[f32], gate: &[f32], weight: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), gate.len());
    assert_eq!(x.len(), weight.len());
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (mean_sq + RMS_NORM_EPS).sqrt();
    x.iter()
        .zip(gate)
        .zip(weight)
        .map(|((x, g), w)| w * (x * scale) * sigmoid(*g))
        .collect()
}

/// Per-channel causal convolution followed by SiLU. `history` keeps the last
/// CONV_KERNEL - 1 raw projections, from oldest to most recent.
pub fn conv_step(raw: &[f32], weights: &[f32], history: &mut VecDeque<Vec<f32>>) -> Vec<f32> {
    assert_eq!(weights.len(), raw.len() * CONV_KERNEL);
    let mut output = Vec::with_capacity(raw.len());
    for (channel, kernel) in weights.chunks_exact(CONV_KERNEL).enumerate() {
        let mut z = raw[channel] * kernel[CONV_KERNEL - 1];
        for (lag, past) in history.iter().rev().enumerate() {
            z += past[channel] * kernel[CONV_KERNEL - 2 - lag];
        }
        output.push(z * sigmoid(z));
    }
    if history.len() == CONV_KERNEL - 1 {
        history.pop_front();
    }
    history.push_back(raw.to_vec());
    output
}

/// Splits into HEAD_DIM-sized heads and scales each one to L2 norm `scale`.
pub fn normalized_heads(values: &[f32], scale: f32) -> Vec<Vec<f32>> {
    assert_eq!(values.len() % HEAD_DIM, 0);
    values
        .chunks_exact(HEAD_DIM)
        .map(|head| {
            let sum_sq = head.iter().map(|x| x * x).sum::<f32>();
            let factor = scale / (sum_sq + QK_L2_EPS).sqrt();
            head.iter().map(|x| x * factor).collect()
        })
        .collect()
}

/// Gated DeltaNet coefficients: one per V head and per token. Not to be
/// confused with hyper_mix, which mixes the four residual streams.
pub struct DeltaGates {
    /// `g` in the reference: logarithm of the decay, always <= 0.
    pub log_decay: Vec<f32>,
    /// exp(log_decay) in (0, 1]: the factor that multiplies the memory.
    pub decay: Vec<f32>,
    /// Strength of the write into the memory, in (0, 1).
    pub beta: Vec<f32>,
}

/// Reference: beta = sigmoid(b), g = -exp(A_log) * softplus(a + dt_bias),
/// with a = in_proj_a · mixed and b = in_proj_b · mixed (no convolution).
pub fn delta_gates(mixed: &[f32], w: &GateWeights) -> DeltaGates {
    let a = project(&w.proj_a, mixed);
    let b = project(&w.proj_b, mixed);
    let log_decay: Vec<f32> = a
        .iter()
        .zip(&w.a_log)
        .zip(&w.dt_bias)
        .map(|((a, a_log), bias)| -a_log.exp() * softplus(a + bias))
        .collect();
    DeltaGates {
        decay: log_decay.iter().map(|g| g.exp()).collect(),
        beta: b.iter().map(|b| sigmoid(*b)).collect(),
        log_decay,
    }
}

/// One V head of the delta rule, for one token. `state` is the memory S,
/// row-major [k.len()][v.len()]: state[i * v.len() + j] = S[i][j].
/// Same order as the reference (torch_recurrent_gated_delta_rule):
///   S = decay * S                          forget
///   kv_mem[j] = sum_i S[i][j] * k[i]       what S already stores for key k
///   delta[j] = (v[j] - kv_mem[j]) * beta   correction, not the whole value
///   S[i][j] += k[i] * delta[j]             write
///   out[j] = sum_i S[i][j] * q[i]          read
fn delta_rule_head(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: f32,
    beta: f32,
) -> Vec<f32> {
    let width = v.len();
    assert_eq!(state.len(), k.len() * width);
    assert_eq!(q.len(), k.len());
    for x in state.iter_mut() {
        *x *= decay;
    }
    let mut kv_mem = vec![0.0; width];
    for (row, k_i) in state.chunks_exact(width).zip(k) {
        for (m, s) in kv_mem.iter_mut().zip(row) {
            *m += s * k_i;
        }
    }
    let delta: Vec<f32> = v.iter().zip(&kv_mem).map(|(v, m)| (v - m) * beta).collect();
    let mut out = vec![0.0; width];
    for ((row, k_i), q_i) in state.chunks_exact_mut(width).zip(k).zip(q) {
        for ((s, d), o) in row.iter_mut().zip(&delta).zip(out.iter_mut()) {
            *s += k_i * d;
            *o += *s * q_i;
        }
    }
    out
}

/// The delta rule for one token on all the V heads. `memory` is
/// [V_HEADS][HEAD_DIM][HEAD_DIM] (head, k, v), like the reference state.
/// V head h uses Q/K head h / 2. Returns [V_HEADS * HEAD_DIM].
pub fn delta_rule_step(
    memory: &mut [f32],
    query_heads: &[Vec<f32>],
    key_heads: &[Vec<f32>],
    value: &[f32],
    gates: &DeltaGates,
) -> Vec<f32> {
    let head_memory = HEAD_DIM * HEAD_DIM;
    assert_eq!(memory.len(), V_HEADS * head_memory);
    let mut out = Vec::with_capacity(V_DIM);
    for h in 0..V_HEADS {
        out.extend(delta_rule_head(
            &mut memory[h * head_memory..(h + 1) * head_memory],
            &query_heads[h / GROUP],
            &key_heads[h / GROUP],
            &value[h * HEAD_DIM..(h + 1) * HEAD_DIM],
            gates.decay[h],
            gates.beta[h],
        ));
    }
    out
}

/// What one linear attention layer remembers between the tokens of one sequence: the
/// convolution history and the recurrent memory of the delta rule.
pub struct LinearAttentionState {
    history: VecDeque<Vec<f32>>,
    memory: Vec<f32>, // [V_HEADS][HEAD_DIM][HEAD_DIM] (head, k, v)
}

// Written by hand: the derived Default would give an empty `memory`, but the
// memory must start as 32 × 128 × 128 zeros.
impl Default for LinearAttentionState {
    fn default() -> Self {
        Self {
            history: VecDeque::new(),
            memory: vec![0.0; V_HEADS * HEAD_DIM * HEAD_DIM],
        }
    }
}

impl LinearAttentionState {
    /// The recurrent memory, for tests.
    #[cfg(test)]
    pub fn memory(&self) -> &[f32] {
        &self.memory
    }
}

/// Everything the linear attention block computes for one token.
pub struct AttentionOutputs {
    pub query: Vec<f32>,            // [QK_DIM], after conv + SiLU, before the L2 norm
    pub key: Vec<f32>,              // [QK_DIM]
    pub value: Vec<f32>,            // [V_DIM]
    pub query_heads: Vec<Vec<f32>>, // [16][HEAD_DIM], L2 norm × 1/sqrt(HEAD_DIM)
    pub key_heads: Vec<Vec<f32>>,   // [16][HEAD_DIM], L2 norm
    pub gates: DeltaGates,
    pub core_attn_out: Vec<f32>, // [V_HEADS × HEAD_DIM], output of the delta rule
    pub z: Vec<f32>,             // [V_DIM], in_proj_z · mixed, the output gate
    pub attn_out: Vec<f32>,      // [WIDTH], out_proj of the gated, normalized heads
}

/// The whole block for one token: `mixed` (the hyper connection output) in,
/// `attn_out` and the intermediate results out. Updates `state`.
pub fn linear_attention_step(
    weights: &LinearAttentionWeights,
    mixed: &[f32],
    state: &mut LinearAttentionState,
) -> AttentionOutputs {
    let LinearAttentionWeights {
        qkv,
        gates: gate_weights,
        output,
    } = weights;
    let raw = project(&qkv.projection, mixed);
    let activated = conv_step(&raw, &qkv.conv, &mut state.history);
    let (query, rest) = activated.split_at(QK_DIM);
    let (key, value) = rest.split_at(QK_DIM);
    let query_heads = normalized_heads(query, 1.0 / (HEAD_DIM as f32).sqrt());
    let key_heads = normalized_heads(key, 1.0);
    let gates = delta_gates(mixed, gate_weights);
    let core_attn_out = delta_rule_step(&mut state.memory, &query_heads, &key_heads, value, &gates);

    // Output gate: each V head is normalized and multiplied by sigmoid(z).
    let z = project(&output.proj_z, mixed);
    let mut gated = Vec::with_capacity(V_DIM);
    for (head, z_head) in core_attn_out
        .chunks_exact(HEAD_DIM)
        .zip(z.chunks_exact(HEAD_DIM))
    {
        gated.extend(gated_rms_norm(head, z_head, &output.norm));
    }
    let attn_out = project(&output.out_proj, &gated);
    AttentionOutputs {
        query: query.to_vec(),
        key: key.to_vec(),
        value: value.to_vec(),
        query_heads,
        key_heads,
        gates,
        core_attn_out,
        z,
        attn_out,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::close;

    #[test]
    fn delta_rule_head_on_a_hand_checked_example() {
        // Keys and queries of length 2, values of length 2. S starts at zero.
        let mut s = vec![0.0; 4]; // [[0, 0], [0, 0]]

        // Token 1: k = [1, 0], v = [2, 3], q = [1, 0], decay = 1, beta = 1.
        // kv_mem = Sᵀk = [0, 0], so delta = v = [2, 3].
        // S = [[2, 3], [0, 0]]. out = Sᵀq = row 0 = [2, 3].
        let out = delta_rule_head(&mut s, &[1.0, 0.0], &[1.0, 0.0], &[2.0, 3.0], 1.0, 1.0);
        assert!(close(&out, &[2.0, 3.0]));
        assert!(close(&s, &[2.0, 3.0, 0.0, 0.0]));

        // Token 2: the same (k, v), q = [0.5, 0.5]. The memory already holds
        // v for k: kv_mem = [2, 3], so delta = v - kv_mem = [0, 0] and S does
        // not change (the value is not doubled).
        // out = 0.5 * row 0 + 0.5 * row 1 = [1, 1.5].
        let out = delta_rule_head(&mut s, &[0.5, 0.5], &[1.0, 0.0], &[2.0, 3.0], 1.0, 1.0);
        assert!(close(&out, &[1.0, 1.5]));
        assert!(close(&s, &[2.0, 3.0, 0.0, 0.0]));

        // Token 3: k = [0, 1], v = [4, 2], q = [1, 1], decay = 0.5, beta = 0.5.
        // Forget: S = [[1, 1.5], [0, 0]]. kv_mem = Sᵀk = row 1 = [0, 0].
        // delta = ([4, 2] - [0, 0]) * 0.5 = [2, 1]. Write on row 1:
        // S = [[1, 1.5], [2, 1]]. out = row 0 + row 1 = [3, 2.5].
        let out = delta_rule_head(&mut s, &[1.0, 1.0], &[0.0, 1.0], &[4.0, 2.0], 0.5, 0.5);
        assert!(close(&out, &[3.0, 2.5]));
        assert!(close(&s, &[1.0, 1.5, 2.0, 1.0]));
    }

    #[test]
    fn gated_rms_norm_on_a_hand_checked_example() {
        // x = [3, 4]: mean(x²) = 12.5, rms = sqrt(12.5 + 1e-6) ≈ 3.5355339.
        // Normalized: [0.8485281, 1.1313708]. weight = [2, 1] (plain weight · x).
        // gate = [0, ln 3]: sigmoid = [0.5, 0.75].
        // out = [2 · 0.8485281 · 0.5, 1 · 1.1313708 · 0.75] = [0.8485281, 0.8485281].
        let out = gated_rms_norm(&[3.0, 4.0], &[0.0, 3.0_f32.ln()], &[2.0, 1.0]);
        assert!(close(&out, &[0.8485281, 0.8485281]));
    }

    #[test]
    fn delta_gates_on_a_hand_checked_example() {
        // Two heads, 2-component input. Head 0: a = 1, b = 0. Head 1: a = -1, b = 2.
        let weights = GateWeights {
            proj_a: vec![1.0, 0.0, 1.0, -1.0],
            proj_b: vec![0.0, 0.0, 0.0, 1.0],
            a_log: vec![0.0, 2.0_f32.ln()],
            dt_bias: vec![0.0, 1.0],
        };
        let gates = delta_gates(&[1.0, 2.0], &weights);
        // Head 0: -e^0 * softplus(1 + 0) = -ln(1 + e). Head 1: -2 * softplus(-1 + 1) = -2 ln 2.
        let expected = [-(1.0 + 1.0_f32.exp()).ln(), -2.0 * 2.0_f32.ln()];
        for h in 0..2 {
            assert!((gates.log_decay[h] - expected[h]).abs() < 1e-6);
            assert!((gates.decay[h] - expected[h].exp()).abs() < 1e-6);
        }
        assert!((gates.beta[0] - 0.5).abs() < 1e-6);
        assert!((gates.beta[1] - sigmoid(2.0)).abs() < 1e-6);
    }

    #[test]
    fn convolution_keeps_three_previous_raw_values_in_order() {
        let mut history = VecDeque::new();
        let weights = [0.1, 0.2, 0.3, 0.4];
        for (value, expected) in [(1.0, 0.4), (2.0, 1.1), (3.0, 2.0), (4.0, 3.0), (5.0, 4.0)] {
            let result = conv_step(&[value], &weights, &mut history);
            assert!((result[0] - expected * sigmoid(expected)).abs() < 1e-6);
        }
        assert_eq!(history.len(), 3);
    }
}
