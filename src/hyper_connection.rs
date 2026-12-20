//! Hyper connections: the gate that surrounds each block of a layer.
//!
//! Reference: Qwen4MoeTextGatedResidual (the class is the same before the
//! attention block and before the MoE block; only the weights differ).
//! The model keeps four residual streams. A hyper connection combines them
//! into a single vector for the block, then adds the block output back to
//! every stream with its own weight.
//!
//!   embedding ─ initial_streams ─► 4 streams
//!   streams ─ hyper_mix (MixWeights) ─► mixed, normalized streams
//!   normalized ─ injection_weights ─► inject
//!   streams, block_out, inject ─ reinject ─► new streams
//!
//! `initial_streams` lives here because the four streams exist only for the
//! hyper connections: they are its state, and it is what creates them.

use crate::config::{RMS_NORM_EPS, STREAMS, WIDTH};
use crate::ops::{group_rms_norm, project, sigmoid};
use crate::weights::WeightSource;
use crate::Result;

const RANK: usize = 256; // hc_lowrank

/// The weights that combine the four residual streams into one vector (the
/// `hyper_mix` part of Qwen4MoeTextGatedResidual). The final mixer of the
/// model head has exactly these and nothing else, so they are a struct of
/// their own, reused by `HyperConnWeights` and by `head.rs`.
pub struct MixWeights {
    pub norm: Vec<f32>, // [STREAMS × WIDTH]
    pub down: Vec<f32>, // [RANK, STREAMS × WIDTH]
    pub up: Vec<f32>,   // [STREAMS × WIDTH, RANK]
}

impl MixWeights {
    /// `prefix` is the full tensor name prefix ending with a dot, e.g.
    /// `model.language_model.hyper_connection_mixer.`.
    pub fn load(src: &mut WeightSource, prefix: &str) -> Result<Self> {
        let full = STREAMS * WIDTH;
        Ok(Self {
            norm: src.tensor(&format!("{prefix}hc_norm.weight"), &[full])?,
            down: src.tensor(
                &format!("{prefix}input_mix_weight_down.weight"),
                &[RANK, full],
            )?,
            up: src.tensor(
                &format!("{prefix}input_mix_weight_up.weight"),
                &[full, RANK],
            )?,
        })
    }
}

/// Weights of the gate of a layer (GatedResidual): the mix of the four streams
/// plus the weights that say how much of the block output each stream receives.
pub struct HyperConnWeights {
    pub mix: MixWeights,
    pub inject: Vec<f32>, // [STREAMS, STREAMS × WIDTH] block_inject_weight
}

impl HyperConnWeights {
    /// `prefix` is the full tensor name prefix of one gate, ending with a dot:
    /// `<layer>.attn_hyper_connection.` (before the attention block) or
    /// `<layer>.mlp_hyper_connection.` (before the MoE block). The class is the same.
    pub fn load(src: &mut WeightSource, prefix: &str) -> Result<Self> {
        Ok(Self {
            mix: MixWeights::load(src, prefix)?,
            inject: src.tensor(
                &format!("{prefix}block_inject_weight.weight"),
                &[STREAMS, STREAMS * WIDTH],
            )?,
        })
    }
}

/// The four residual streams at the start of the first layer: the embedding repeated
/// four times, as Qwen4MoeTextModel does. Returns [STREAMS × WIDTH].
pub fn initial_streams(x: &[f32]) -> Vec<f32> {
    x.repeat(STREAMS)
}

/// Result of `hyper_mix`.
pub struct HyperMix {
    pub mixed: Vec<f32>,      // [WIDTH], the input of the attention block
    pub normalized: Vec<f32>, // [STREAMS × WIDTH], hc_norm of the streams
}

/// Reference: Qwen4MoeTextGatedResidual. Combines the four streams into a
/// single vector `mixed`, the input of the attention block.
pub fn hyper_mix(streams: &[f32], w: &MixWeights) -> HyperMix {
    assert_eq!(streams.len(), STREAMS * WIDTH);
    // hc_norm: each stream is divided by its own rms, then scaled by (1 + weight).
    let normalized = group_rms_norm(streams, &w.norm, WIDTH, RMS_NORM_EPS);
    let mut low = project(&w.down, &normalized);
    for v in &mut low {
        let z = *v / STREAMS as f32;
        *v = z * sigmoid(z);
    }
    let scores = project(&w.up, &low);
    let mut mixed = vec![0.0; WIDTH];
    for (stream, gate) in normalized
        .chunks_exact(WIDTH)
        .zip(scores.chunks_exact(WIDTH))
    {
        for ((out, v), s) in mixed.iter_mut().zip(stream).zip(gate) {
            *out += v * sigmoid(*s);
        }
    }
    for v in &mut mixed {
        *v /= STREAMS as f32;
    }
    HyperMix { mixed, normalized }
}

/// How much of the attention output each stream receives:
/// inject[s] = 2 · sigmoid(block_inject_weight[s] · normalized / STREAMS), in (0, 2).
pub fn injection_weights(normalized: &[f32], w: &HyperConnWeights) -> Vec<f32> {
    project(&w.inject, normalized)
        .iter()
        .map(|v| 2.0 * sigmoid(v / STREAMS as f32))
        .collect()
}

/// Adds a block output (attention or MoE) to every stream, scaled by its own
/// weight: new[s] = streams[s] + inject[s] · block_out.
pub fn reinject(streams: &[f32], block_out: &[f32], inject: &[f32]) -> Vec<f32> {
    assert_eq!(streams.len(), inject.len() * block_out.len());
    let mut result = Vec::with_capacity(streams.len());
    for (stream, weight) in streams.chunks_exact(block_out.len()).zip(inject) {
        result.extend(stream.iter().zip(block_out).map(|(s, a)| s + weight * a));
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reinject_scales_the_attention_output_per_stream() {
        // Two streams of two components, attn_out = [1, 2], weights [0, 2].
        let out = reinject(&[10.0, 20.0, 30.0, 40.0], &[1.0, 2.0], &[0.0, 2.0]);
        assert_eq!(out, [10.0, 20.0, 32.0, 44.0]);
    }
}
