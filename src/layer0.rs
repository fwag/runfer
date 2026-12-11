//! Layer 0 of Qwen4-35B-A3B, from the embedding to the delta-rule coefficients.
//!
//! The three weight groups follow the branches of the computation:
//!   embedding ─ hyper_mix (HyperConnWeights) ─► mixed
//!   mixed ─ project + conv_step (QkvWeights) ─► Q, K, V
//!   mixed ─ delta_gates (GateWeights) ─► log_decay, decay, beta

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

/// All the layer 0 weights used so far.
pub struct Layer0 {
    pub hyper: HyperConnWeights,
    pub qkv: QkvWeights,
    pub gates: GateWeights,
}

/// What layer 0 remembers between the tokens of one sequence. For now only
/// the convolution history; the recurrent memory will be added here.
#[derive(Default)]
pub struct Layer0State {
    history: VecDeque<Vec<f32>>,
}

/// Everything layer 0 computes for one token, before the delta rule.
pub struct TokenOutputs {
    pub mixed: Vec<f32>, // [WIDTH]
    pub query: Vec<f32>, // [QK_DIM], after conv + SiLU, before the L2 norm
    pub key: Vec<f32>,   // [QK_DIM]
    pub value: Vec<f32>, // [V_DIM]
    pub gates: DeltaGates,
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
        TokenOutputs {
            query: query.to_vec(),
            key: key.to_vec(),
            value: value.to_vec(),
            gates: delta_gates(&mixed, &self.gates),
            mixed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
