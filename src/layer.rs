//! One decoder layer of Qwen4-35B-A3B, from the input streams to the layer
//! output: the composition of the hyper connections, the linear attention block and the
//! MoE block.
//!
//! The weight groups follow the branches of the computation:
//!   embedding ─ initial_streams ─► 4 streams
//!   streams ─ hyper_mix (HyperConnWeights) ─► mixed, normalized streams
//!   mixed ─ linear attention (see linear_attention.rs) ─► attn_out
//!   normalized ─ injection_weights ─► inject
//!   streams, attn_out, inject ─ reinject ─► new streams
//!   new streams ─ hyper_mix (mlp_hyper) ─► moe_input, normalized
//!   moe_input ─ MoE block (see moe.rs) ─► moe_out
//!   normalized ─ injection_weights (mlp_hyper) ─► moe_inject
//!   streams, moe_out, moe_inject ─ reinject ─► layer_out

use crate::config::{is_full_attention, LAYERS};
use crate::hyper_connection::{hyper_mix, injection_weights, reinject, HyperConnWeights, HyperMix};
use crate::linear_attention::{
    linear_attention_step, DeltaGates, LinearAttentionState, LinearAttentionWeights,
};
use crate::moe::{moe_step, MoeWeights, Routing};
use crate::weights::WeightSource;
use crate::Result;

/// The layer (0-based) that has a PLE block (per-layer embeddings): the
/// config lists `ple_layer_ids: [2]` and the reference decoder layer builds
/// `self.ple` when `layer_idx + 1 in ple_layer_ids`, so the id is 1-based and
/// the layer is index 1. PLE runs before the attention hyper connection.
const PLE_LAYER: usize = 1;

/// A linear attention decoder layer with all its weights, except the routed
/// experts (read on demand).
pub struct Layer {
    pub hyper: HyperConnWeights,
    pub mlp_hyper: HyperConnWeights,
    pub attention: LinearAttentionWeights,
    pub moe: MoeWeights,
}

/// Everything a layer computes for one token.
pub struct TokenOutputs {
    pub mixed: Vec<f32>,            // [WIDTH]
    pub query: Vec<f32>,            // [QK_DIM], after conv + SiLU, before the L2 norm
    pub key: Vec<f32>,              // [QK_DIM]
    pub value: Vec<f32>,            // [V_DIM]
    pub query_heads: Vec<Vec<f32>>, // [16][HEAD_DIM], L2 norm × 1/sqrt(HEAD_DIM)
    pub key_heads: Vec<Vec<f32>>,   // [16][HEAD_DIM], L2 norm
    pub gates: DeltaGates,
    pub core_attn_out: Vec<f32>, // [V_HEADS × HEAD_DIM], output of the delta rule
    pub z: Vec<f32>,             // [V_DIM], in_proj_z · mixed, the output gate
    pub attn_out: Vec<f32>,      // [WIDTH], out_proj of the gated, normalized heads
    pub inject: Vec<f32>,        // [STREAMS], weight of attn_out in each stream
    pub streams: Vec<f32>,       // [STREAMS × WIDTH], the updated streams
    pub moe_input: Vec<f32>,     // [WIDTH], mlp_hyper_connection output
    pub moe_inject: Vec<f32>,    // [STREAMS], weight of the MoE output in each stream
    pub router_logits: Vec<f32>, // [EXPERTS]
    pub routing: Routing,        // top-8 experts and their renormalized weights
    pub expert_out: Vec<f32>,    // [WIDTH], weighted sum of the 8 routed experts
    pub shared_expert_out: Vec<f32>, // [WIDTH], shared expert before its gate
    pub shared_gate: f32,        // sigmoid(shared_expert_gate · moe_input)
    pub moe_out: Vec<f32>,       // [WIDTH], expert_out + shared_gate · shared_expert_out
    pub layer_out: Vec<f32>,     // [STREAMS × WIDTH], the streams after the whole layer
}

fn check_supported(index: usize) -> Result<()> {
    if index >= LAYERS {
        return Err(format!("layer {index} does not exist: the model has {LAYERS} layers").into());
    }
    if is_full_attention(index) {
        return Err(format!("layer {index} is full_attention: not implemented yet").into());
    }
    if index == PLE_LAYER {
        return Err(format!("layer {index} has a PLE block: not implemented yet").into());
    }
    Ok(())
}

impl Layer {
    /// Loads layer `index` (0-based). Fails, before reading any weight, for
    /// the layers that are not implemented yet: full attention and PLE.
    pub fn load(src: &mut WeightSource, index: usize) -> Result<Self> {
        check_supported(index)?;
        let prefix = format!("model.language_model.layers.{index}.");
        Ok(Self {
            hyper: HyperConnWeights::load(src, &format!("{prefix}attn_hyper_connection."))?,
            mlp_hyper: HyperConnWeights::load(src, &format!("{prefix}mlp_hyper_connection."))?,
            attention: LinearAttentionWeights::load(src, &prefix)?,
            moe: MoeWeights::load(src, &prefix)?,
        })
    }

    /// Processes one token. `streams` are its four residual streams
    /// (`initial_streams` of the embedding); `state` carries the history of
    /// the previous tokens of the same sequence. `src` provides the routed
    /// experts chosen for this token.
    pub fn step(
        &self,
        streams: &[f32],
        state: &mut LinearAttentionState,
        src: &mut WeightSource,
    ) -> Result<TokenOutputs> {
        let HyperMix { mixed, normalized } = hyper_mix(streams, &self.hyper);
        let attention = linear_attention_step(&self.attention, &mixed, state);
        let inject = injection_weights(&normalized, &self.hyper);
        let streams = reinject(streams, &attention.attn_out, &inject);

        // MoE side: same gate class on the new streams.
        let HyperMix {
            mixed: moe_input,
            normalized: moe_normalized,
        } = hyper_mix(&streams, &self.mlp_hyper);
        let moe_inject = injection_weights(&moe_normalized, &self.mlp_hyper);
        let moe = moe_step(&self.moe, src, &moe_input)?;
        let layer_out = reinject(&streams, &moe.moe_out, &moe_inject);

        Ok(TokenOutputs {
            query: attention.query,
            key: attention.key,
            value: attention.value,
            query_heads: attention.query_heads,
            key_heads: attention.key_heads,
            gates: attention.gates,
            core_attn_out: attention.core_attn_out,
            mixed,
            z: attention.z,
            attn_out: attention.attn_out,
            inject,
            streams,
            moe_input,
            moe_inject,
            router_logits: moe.router_logits,
            routing: moe.routing,
            expert_out: moe.expert_out,
            shared_expert_out: moe.shared.out,
            shared_gate: moe.shared.gate,
            moe_out: moe.moe_out,
            layer_out,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{STREAMS, WIDTH};
    use crate::hyper_connection::initial_streams;
    use crate::linear_attention::{HEAD_DIM, V_DIM, V_HEADS};
    use crate::moe::{EXPERTS, TOP_K};
    use crate::safetensors::Shard;
    use std::path::Path;

    /// Asserts that every element is within abs + rel tolerance (2e-5 each)
    /// of the expected value, and returns the maximum absolute difference
    /// for printing.
    fn assert_close(label: &str, actual: &[f32], expected: &[f32]) -> f32 {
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
    fn unsupported_layers_are_refused_before_loading_any_weight() {
        // The check comes before any tensor is read: these layers have no
        // weights in the extracts, so a failure other than the expected
        // message would show up here.
        let mut source = WeightSource::extracts().unwrap();
        let mut message = |index| Layer::load(&mut source, index).err().unwrap().to_string();
        assert_eq!(message(3), "layer 3 is full_attention: not implemented yet");
        assert_eq!(
            message(39),
            "layer 39 is full_attention: not implemented yet"
        );
        assert_eq!(message(1), "layer 1 has a PLE block: not implemented yet");
        assert!(message(40).contains("layer 40 does not exist"));
    }

    #[test]
    fn memory_and_output_match_the_oracle_on_the_sky_prompt() {
        let mut source = WeightSource::extracts().unwrap();
        let layer = Layer::load(&mut source, 0).unwrap();
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/golden_sky_layer0.safetensors");
        let mut golden = Shard::open(&path).unwrap();
        let state_ref = golden.read("state").unwrap().data;
        let out_ref = golden.read("core_attn_out").unwrap().data;
        let z_ref = golden.read("z").unwrap().data;
        let attn_ref = golden.read("attn_out").unwrap().data;
        let inject_ref = golden.read("inject").unwrap().data;
        let streams_ref = golden.read("streams").unwrap().data;
        let moe_input_ref = golden.read("moe_input").unwrap().data;
        let logits_ref = golden.read("router_logits").unwrap().data;
        let weights_ref = golden.read("expert_weights").unwrap().data;
        let moe_inject_ref = golden.read("moe_inject").unwrap().data;
        let expert_out_ref = golden.read("expert_out").unwrap().data;
        let shared_out_ref = golden.read("shared_expert_out").unwrap().data;
        let shared_gate_ref = golden.read("shared_gate").unwrap().data;
        let moe_out_ref = golden.read("moe_out").unwrap().data;
        let layer_out_ref = golden.read("layer_out").unwrap().data;
        let ids_ref = golden.read("expert_ids").unwrap().data;
        let state_len = V_HEADS * HEAD_DIM * HEAD_DIM;
        let out_len = V_HEADS * HEAD_DIM;

        let mut state = LinearAttentionState::default();
        for (i, token) in [1719, 12515, 369].into_iter().enumerate() {
            let x = source.embedding(token, WIDTH).unwrap();
            let out = layer
                .step(&initial_streams(&x), &mut state, &mut source)
                .unwrap();
            let state_diff = assert_close(
                &format!("token {i} state"),
                state.memory(),
                &state_ref[i * state_len..(i + 1) * state_len],
            );
            let out_diff = assert_close(
                &format!("token {i} core_attn_out"),
                &out.core_attn_out,
                &out_ref[i * out_len..(i + 1) * out_len],
            );
            let z_diff = assert_close(
                &format!("token {i} z"),
                &out.z,
                &z_ref[i * V_DIM..][..V_DIM],
            );
            let attn_diff = assert_close(
                &format!("token {i} attn_out"),
                &out.attn_out,
                &attn_ref[i * WIDTH..][..WIDTH],
            );
            let inject_diff = assert_close(
                &format!("token {i} inject"),
                &out.inject,
                &inject_ref[i * STREAMS..][..STREAMS],
            );
            let streams_len = STREAMS * WIDTH;
            let streams_diff = assert_close(
                &format!("token {i} streams"),
                &out.streams,
                &streams_ref[i * streams_len..][..streams_len],
            );
            let moe_input_diff = assert_close(
                &format!("token {i} moe_input"),
                &out.moe_input,
                &moe_input_ref[i * WIDTH..][..WIDTH],
            );
            let logits_diff = assert_close(
                &format!("token {i} router_logits"),
                &out.router_logits,
                &logits_ref[i * EXPERTS..][..EXPERTS],
            );
            let weights_diff = assert_close(
                &format!("token {i} expert_weights"),
                &out.routing.weights,
                &weights_ref[i * TOP_K..][..TOP_K],
            );
            let moe_inject_diff = assert_close(
                &format!("token {i} moe_inject"),
                &out.moe_inject,
                &moe_inject_ref[i * STREAMS..][..STREAMS],
            );
            let expert_out_diff = assert_close(
                &format!("token {i} expert_out"),
                &out.expert_out,
                &expert_out_ref[i * WIDTH..][..WIDTH],
            );
            let shared_out_diff = assert_close(
                &format!("token {i} shared_expert_out"),
                &out.shared_expert_out,
                &shared_out_ref[i * WIDTH..][..WIDTH],
            );
            let shared_gate_diff = assert_close(
                &format!("token {i} shared_gate"),
                &[out.shared_gate],
                &shared_gate_ref[i..][..1],
            );
            let moe_out_diff = assert_close(
                &format!("token {i} moe_out"),
                &out.moe_out,
                &moe_out_ref[i * WIDTH..][..WIDTH],
            );
            let layer_out_diff = assert_close(
                &format!("token {i} layer_out"),
                &out.layer_out,
                &layer_out_ref[i * streams_len..][..streams_len],
            );
            // The IDs must match exactly (stored as exact small floats).
            let ids: Vec<f32> = out.routing.experts.iter().map(|&e| e as f32).collect();
            assert_eq!(ids, ids_ref[i * TOP_K..][..TOP_K], "token {i} expert_ids");
            println!(
                "token {i}: moe_input {moe_input_diff:.3e}, router_logits {logits_diff:.3e}, \
                 expert_weights {weights_diff:.3e}, moe_inject {moe_inject_diff:.3e}"
            );
            println!(
                "token {i}: expert_out {expert_out_diff:.3e}, shared_expert_out {shared_out_diff:.3e}, \
                 shared_gate {shared_gate_diff:.3e}, moe_out {moe_out_diff:.3e}, \
                 layer_out {layer_out_diff:.3e}"
            );
            println!(
                "token {i}: state {state_diff:.3e}, core_attn_out {out_diff:.3e}, z {z_diff:.3e}, \
                 attn_out {attn_diff:.3e}, inject {inject_diff:.3e}, streams {streams_diff:.3e}"
            );
        }
    }
}
