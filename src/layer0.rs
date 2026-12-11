//! Layer 0 di Qwen4-35B-A3B, dall'embedding ai coefficienti della regola delta.
//!
//! I tre gruppi di pesi seguono i rami del calcolo:
//!   embedding ─ first_gate (HyperConnWeights) ─► mixed
//!   mixed ─ project + conv_step (QkvWeights) ─► Q, K, V
//!   mixed ─ delta_gates (GateWeights) ─► log_decay, decay, beta

use crate::ops::{project, sigmoid, softplus};
use crate::weights::WeightSource;
use crate::Result;
use std::collections::VecDeque;

// Dimensioni dalla config ufficiale (data/config.json, text_config).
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

/// Pesi del gate che combina i quattro stream residui (GatedResidual).
pub struct HyperConnWeights {
    pub norm: Vec<f32>, // [STREAMS × WIDTH]
    pub down: Vec<f32>, // [RANK, STREAMS × WIDTH]
    pub up: Vec<f32>,   // [STREAMS × WIDTH, RANK]
}

/// Pesi del ramo Q/K/V: proiezione e convoluzione causale per canale.
pub struct QkvWeights {
    pub projection: Vec<f32>, // [2·QK_DIM + V_DIM, WIDTH]
    pub conv: Vec<f32>,       // [2·QK_DIM + V_DIM, 1, CONV_KERNEL]
}

/// Pesi dei coefficienti della Gated DeltaNet.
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

/// Riferimento: Qwen4MoeTextGatedResidual. Combina i quattro stream in un
/// solo vettore `mixed`, l'ingresso dell'attenzione.
pub fn first_gate(x: &[f32], w: &HyperConnWeights) -> Vec<f32> {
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

/// Convoluzione causale per canale seguita da SiLU. `history` conserva le
/// ultime CONV_KERNEL - 1 proiezioni grezze, dalla più vecchia alla più recente.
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

/// Divide in teste da HEAD_DIM e porta ciascuna a norma L2 `scale`.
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

/// Coefficienti della Gated DeltaNet: uno per testa V e per token. Da non
/// confondere con first_gate, che mescola i quattro stream residui.
pub struct DeltaGates {
    /// g del riferimento: logaritmo del decadimento, sempre <= 0.
    pub log_decay: Vec<f32>,
    /// exp(log_decay) in (0, 1]: il fattore che moltiplica la memoria.
    pub decay: Vec<f32>,
    /// Intensità della scrittura nella memoria, in (0, 1).
    pub beta: Vec<f32>,
}

/// Riferimento: beta = sigmoid(b), g = -exp(A_log) * softplus(a + dt_bias),
/// con a = in_proj_a · mixed e b = in_proj_b · mixed (nessuna convoluzione).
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_gates_on_a_hand_checked_example() {
        // Due teste, ingresso di 2 componenti. Testa 0: a = 1, b = 0. Testa 1: a = -1, b = 2.
        let weights = GateWeights {
            proj_a: vec![1.0, 0.0, 1.0, -1.0],
            proj_b: vec![0.0, 0.0, 0.0, 1.0],
            a_log: vec![0.0, 2.0_f32.ln()],
            dt_bias: vec![0.0, 1.0],
        };
        let gates = delta_gates(&[1.0, 2.0], &weights);
        // Testa 0: -e^0 * softplus(1 + 0) = -ln(1 + e). Testa 1: -2 * softplus(-1 + 1) = -2 ln 2.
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
