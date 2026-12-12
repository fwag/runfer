//! Layer 0 of Qwen4-35B-A3B, from the embedding to the output of the delta rule.
//!
//! The three weight groups follow the branches of the computation:
//!   embedding ─ hyper_mix (HyperConnWeights) ─► mixed
//!   mixed ─ project + conv_step (QkvWeights) ─► Q, K, V
//!   mixed ─ delta_gates (GateWeights) ─► log_decay, decay, beta
//!   Q, K, V, gates ─ delta_rule_step (memory) ─► core_attn_out

use crate::ops::{project, sigmoid, softplus};
use crate::weights::WeightSource;
use crate::Result;
use std::collections::VecDeque;

// Dimensions from the official config (data/config.json, text_config).
pub const WIDTH: usize = 2048; // hidden_size
pub const STREAMS: usize = 4; // hc_count
pub const RANK: usize = 256; // hc_lowrank
pub const HEAD_DIM: usize = 128; // linear_key_head_dim = linear_value_head_dim
pub const QK_DIM: usize = 16 * HEAD_DIM; // linear_num_key_heads × head_dim
pub const V_DIM: usize = 32 * HEAD_DIM; // linear_num_value_heads × head_dim
pub const V_HEADS: usize = 32; // linear_num_value_heads
pub const CONV_KERNEL: usize = 4; // linear_conv_kernel_dim
const RMS_NORM_EPS: f32 = 1e-6;
const QK_L2_EPS: f32 = 1e-6;
const GROUP: usize = 2; // V heads per Q/K head: 32 / 16

const HYPER: &str = "model.language_model.layers.0.attn_hyper_connection.";
const LINEAR_ATTN: &str = "model.language_model.layers.0.linear_attn.";

/// Weights of the gate that combines the four residual streams (GatedResidual).
pub struct HyperConnWeights {
    pub norm: Vec<f32>, // [STREAMS × WIDTH]
    pub down: Vec<f32>, // [RANK, STREAMS × WIDTH]
    pub up: Vec<f32>,   // [STREAMS × WIDTH, RANK]
}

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

impl HyperConnWeights {
    pub fn load(src: &mut WeightSource) -> Result<Self> {
        let full = STREAMS * WIDTH;
        Ok(Self {
            norm: src.tensor(&format!("{HYPER}hc_norm.weight"), &[full])?,
            down: src.tensor(
                &format!("{HYPER}input_mix_weight_down.weight"),
                &[RANK, full],
            )?,
            up: src.tensor(&format!("{HYPER}input_mix_weight_up.weight"), &[full, RANK])?,
        })
    }
}

impl QkvWeights {
    pub fn load(src: &mut WeightSource) -> Result<Self> {
        let channels = 2 * QK_DIM + V_DIM;
        Ok(Self {
            projection: src.tensor(
                &format!("{LINEAR_ATTN}in_proj_qkv.weight"),
                &[channels, WIDTH],
            )?,
            conv: src.tensor(
                &format!("{LINEAR_ATTN}conv1d.weight"),
                &[channels, 1, CONV_KERNEL],
            )?,
        })
    }
}

impl GateWeights {
    pub fn load(src: &mut WeightSource) -> Result<Self> {
        Ok(Self {
            proj_a: src.tensor(&format!("{LINEAR_ATTN}in_proj_a.weight"), &[V_HEADS, WIDTH])?,
            proj_b: src.tensor(&format!("{LINEAR_ATTN}in_proj_b.weight"), &[V_HEADS, WIDTH])?,
            a_log: src.tensor(&format!("{LINEAR_ATTN}A_log"), &[V_HEADS])?,
            dt_bias: src.tensor(&format!("{LINEAR_ATTN}dt_bias"), &[V_HEADS])?,
        })
    }
}

/// Reference: Qwen4MoeTextGatedResidual. Combines the four streams into a
/// single vector `mixed`, the input of the attention block.
pub fn hyper_mix(x: &[f32], w: &HyperConnWeights) -> Vec<f32> {
    // At layer zero all four residual streams start from the same embedding.
    let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + RMS_NORM_EPS).sqrt();
    let mut normalized = Vec::with_capacity(w.norm.len());
    for weights in w.norm.chunks_exact(x.len()) {
        normalized.extend(x.iter().zip(weights).map(|(v, w)| (v / rms) * (1.0 + w)));
    }
    let mut low = project(&w.down, &normalized);
    for v in &mut low {
        let z = *v / STREAMS as f32;
        *v = z * sigmoid(z);
    }
    let scores = project(&w.up, &low);
    let mut mixed = vec![0.0; x.len()];
    for (stream, gate) in normalized
        .chunks_exact(x.len())
        .zip(scores.chunks_exact(x.len()))
    {
        for ((out, v), s) in mixed.iter_mut().zip(stream).zip(gate) {
            *out += v * sigmoid(*s);
        }
    }
    for v in &mut mixed {
        *v /= STREAMS as f32;
    }
    mixed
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

/// All the layer 0 weights used so far.
pub struct Layer0 {
    pub hyper: HyperConnWeights,
    pub qkv: QkvWeights,
    pub gates: GateWeights,
}

/// What layer 0 remembers between the tokens of one sequence: the
/// convolution history and the recurrent memory of the delta rule.
pub struct Layer0State {
    history: VecDeque<Vec<f32>>,
    memory: Vec<f32>, // [V_HEADS][HEAD_DIM][HEAD_DIM] (head, k, v)
}

// Written by hand: the derived Default would give an empty `memory`, but the
// memory must start as 32 × 128 × 128 zeros.
impl Default for Layer0State {
    fn default() -> Self {
        Self {
            history: VecDeque::new(),
            memory: vec![0.0; V_HEADS * HEAD_DIM * HEAD_DIM],
        }
    }
}

impl Layer0State {
    /// The recurrent memory, for tests.
    #[cfg(test)]
    pub fn memory(&self) -> &[f32] {
        &self.memory
    }
}

/// Everything layer 0 computes for one token, up to the delta rule output.
pub struct TokenOutputs {
    pub mixed: Vec<f32>,            // [WIDTH]
    pub query: Vec<f32>,            // [QK_DIM], after conv + SiLU, before the L2 norm
    pub key: Vec<f32>,              // [QK_DIM]
    pub value: Vec<f32>,            // [V_DIM]
    pub query_heads: Vec<Vec<f32>>, // [16][HEAD_DIM], L2 norm × 1/sqrt(HEAD_DIM)
    pub key_heads: Vec<Vec<f32>>,   // [16][HEAD_DIM], L2 norm
    pub gates: DeltaGates,
    pub core_attn_out: Vec<f32>, // [V_HEADS × HEAD_DIM], output of the delta rule
}

impl Layer0 {
    pub fn load(src: &mut WeightSource) -> Result<Self> {
        Ok(Self {
            hyper: HyperConnWeights::load(src)?,
            qkv: QkvWeights::load(src)?,
            gates: GateWeights::load(src)?,
        })
    }

    /// Processes one token. `x` is its embedding; `state` carries the
    /// history of the previous tokens of the same sequence.
    pub fn step(&self, x: &[f32], state: &mut Layer0State) -> TokenOutputs {
        let mixed = hyper_mix(x, &self.hyper);
        let raw = project(&self.qkv.projection, &mixed);
        let activated = conv_step(&raw, &self.qkv.conv, &mut state.history);
        let (query, rest) = activated.split_at(QK_DIM);
        let (key, value) = rest.split_at(QK_DIM);
        let query_heads = normalized_heads(query, 1.0 / (HEAD_DIM as f32).sqrt());
        let key_heads = normalized_heads(key, 1.0);
        let gates = delta_gates(&mixed, &self.gates);
        let core_attn_out =
            delta_rule_step(&mut state.memory, &query_heads, &key_heads, value, &gates);
        TokenOutputs {
            query: query.to_vec(),
            key: key.to_vec(),
            value: value.to_vec(),
            query_heads,
            key_heads,
            gates,
            core_attn_out,
            mixed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::Shard;
    use std::path::Path;

    fn close(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-6)
    }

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

    /// Maximum absolute difference; fails if any element is outside
    /// abs + rel tolerance.
    fn max_diff(label: &str, actual: &[f32], expected: &[f32]) -> f32 {
        assert_eq!(actual.len(), expected.len(), "{label}: length");
        let diffs = actual.iter().zip(expected).map(|(a, e)| (a - e).abs());
        let max = diffs.fold(0.0_f32, f32::max);
        let within = actual
            .iter()
            .zip(expected)
            .all(|(a, e)| (a - e).abs() <= 2e-5 + 2e-5 * e.abs());
        assert!(within, "{label}: max abs diff {max:.3e}");
        max
    }

    #[test]
    fn memory_and_output_match_the_oracle_on_the_sky_prompt() {
        let mut source = WeightSource::extracts().unwrap();
        let layer = Layer0::load(&mut source).unwrap();
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/golden_sky_layer0.safetensors");
        let mut golden = Shard::open(&path).unwrap();
        let state_ref = golden.read("state").unwrap().data;
        let out_ref = golden.read("core_attn_out").unwrap().data;
        let state_len = V_HEADS * HEAD_DIM * HEAD_DIM;
        let out_len = V_HEADS * HEAD_DIM;

        let mut state = Layer0State::default();
        for (i, token) in [1719, 12515, 369].into_iter().enumerate() {
            let x = source.embedding(token, WIDTH).unwrap();
            let out = layer.step(&x, &mut state);
            let state_diff = max_diff(
                &format!("token {i} state"),
                state.memory(),
                &state_ref[i * state_len..(i + 1) * state_len],
            );
            let out_diff = max_diff(
                &format!("token {i} core_attn_out"),
                &out.core_attn_out,
                &out_ref[i * out_len..(i + 1) * out_len],
            );
            println!(
                "token {i}: state max abs diff {state_diff:.3e}, core_attn_out {out_diff:.3e}"
            );
        }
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
