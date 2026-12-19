//! One decoder layer of Qwen4-35B-A3B, from the input streams to the layer
//! output: the composition of the hyper connections, the linear attention block and the
//! MoE block.
//!
//! The weight groups follow the branches of the computation:
//!   embedding ─ initial_streams ─► 4 streams
//!   streams ─ ple_step (layer 1 only, see ple.rs) ─► streams + PLE output
//!   streams ─ hyper_mix (HyperConnWeights) ─► mixed, normalized streams
//!   mixed ─ linear attention (see linear_attention.rs) ─► attn_out
//!   normalized ─ injection_weights ─► inject
//!   streams, attn_out, inject ─ reinject ─► new streams
//!   new streams ─ hyper_mix (mlp_hyper) ─► moe_input, normalized
//!   moe_input ─ MoE block (see moe.rs) ─► moe_out
//!   normalized ─ injection_weights (mlp_hyper) ─► moe_inject
//!   streams, moe_out, moe_inject ─ reinject ─► layer_out

use crate::config::{is_full_attention, LAYERS, PLE_LAYER};
use crate::hyper_connection::{hyper_mix, injection_weights, reinject, HyperConnWeights, HyperMix};
use crate::linear_attention::{
    linear_attention_step, DeltaGates, LinearAttentionState, LinearAttentionWeights,
};
use crate::moe::{moe_step, MoeWeights, Routing};
use crate::ple::{ple_step, PleOutputs, PleState, PleWeights};
use crate::weights::WeightSource;
use crate::Result;

/// A linear attention decoder layer with all its weights, except the routed
/// experts and the n-gram table of the PLE (read on demand).
pub struct Layer {
    pub ple: Option<PleWeights>, // only the PLE layer

    pub hyper: HyperConnWeights,
    pub mlp_hyper: HyperConnWeights,
    pub attention: LinearAttentionWeights,
    pub moe: MoeWeights,
}

/// What a layer remembers between the tokens of one sequence.
pub struct LayerState {
    pub attention: LinearAttentionState,
    pub ple: Option<PleState>, // only the PLE layer
}

/// Everything a layer computes for one token.
pub struct TokenOutputs {
    pub ple: Option<PleOutputs>,    // only the PLE layer; runs first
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
    Ok(())
}

impl Layer {
    /// Loads layer `index` (0-based). Fails, before reading any weight, for
    /// the layers that are not implemented yet: full attention.
    pub fn load(src: &mut WeightSource, index: usize) -> Result<Self> {
        check_supported(index)?;
        let prefix = format!("model.language_model.layers.{index}.");
        Ok(Self {
            ple: (index == PLE_LAYER)
                .then(|| PleWeights::load(src, &prefix))
                .transpose()?,
            hyper: HyperConnWeights::load(src, &format!("{prefix}attn_hyper_connection."))?,
            mlp_hyper: HyperConnWeights::load(src, &format!("{prefix}mlp_hyper_connection."))?,
            attention: LinearAttentionWeights::load(src, &prefix)?,
            moe: MoeWeights::load(src, &prefix)?,
        })
    }

    /// The state of a new sequence.
    pub fn new_state(&self) -> LayerState {
        LayerState {
            attention: LinearAttentionState::default(),
            ple: self.ple.is_some().then(PleState::default),
        }
    }

    /// Processes one token. `token` is its id (the PLE hashes it), `streams`
    /// are its four residual streams (the output of the previous layer, or
    /// `initial_streams` of the embedding); `state` carries the history of
    /// the previous tokens of the same sequence. `src` provides the routed
    /// experts chosen for this token and the n-gram rows.
    pub fn step(
        &self,
        token: usize,
        streams: &[f32],
        state: &mut LayerState,
        src: &mut WeightSource,
    ) -> Result<TokenOutputs> {
        // PLE first: its output is added to the streams before the attention gate.
        let ple = match (&self.ple, &mut state.ple) {
            (Some(weights), Some(ple_state)) => {
                Some(ple_step(weights, src, token, streams, ple_state)?)
            }
            _ => None,
        };
        let streams = ple.as_ref().map_or(streams, |p| &p.streams);
        let HyperMix { mixed, normalized } = hyper_mix(streams, &self.hyper);
        let attention = linear_attention_step(&self.attention, &mixed, &mut state.attention);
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
            ple,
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

        let mut state = layer.new_state();
        for (i, token) in [1719, 12515, 369].into_iter().enumerate() {
            let x = source.embedding(token, WIDTH).unwrap();
            let out = layer
                .step(token, &initial_streams(&x), &mut state, &mut source)
                .unwrap();
            assert!(out.ple.is_none(), "layer 0 has no PLE");
            let state_diff = assert_close(
                &format!("token {i} state"),
                state.attention.memory(),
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

    // --- Layers k >= 1 against the oracle -----------------------------------

    const SKY: [usize; 3] = [1719, 12515, 369];

    fn golden_path(layer: usize) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("data/golden_sky_layer{layer}.safetensors"))
    }

    /// The extracts of layers >= 1 are not versioned: without them the oracle
    /// tests of that layer skip instead of failing. The n-gram rows exist
    /// only for layers with a PLE block, so they are required when the
    /// versioned golden file has `ngram_rows`.
    fn cache_available(layer: usize) -> bool {
        let cache = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/cache");
        let mut names = vec![format!("layer{layer}"), format!("experts_layer{layer}")];
        if Shard::open(&golden_path(layer))
            .unwrap()
            .contains("ngram_rows")
        {
            names.push(format!("ngram_layer{layer}"));
        }
        let present = names
            .iter()
            .all(|name| cache.join(format!("{name}.safetensors")).exists());
        if !present {
            println!(
                "SKIPPED: data/cache/ lacks the layer {layer} files, run tools/prepare_layer.py {layer} to enable this test"
            );
        }
        present
    }

    /// Every key of the golden file with the actual values of one token,
    /// named like the tensors of data/golden_sky_layer{k}.safetensors.
    /// The PLE keys are present only for layers with a PLE block.
    fn layer_keys(out: &TokenOutputs) -> Vec<(&'static str, Vec<f32>)> {
        let flat = |heads: &[Vec<f32>]| heads.concat();
        let mut keys = vec![
            ("mixed", out.mixed.clone()),
            ("query", out.query.clone()),
            ("key", out.key.clone()),
            ("value", out.value.clone()),
            ("query_heads", flat(&out.query_heads)),
            ("key_heads", flat(&out.key_heads)),
            ("log_decay", out.gates.log_decay.clone()),
            ("decay", out.gates.decay.clone()),
            ("beta", out.gates.beta.clone()),
            ("core_attn_out", out.core_attn_out.clone()),
            ("z", out.z.clone()),
            ("attn_out", out.attn_out.clone()),
            ("inject", out.inject.clone()),
            ("streams", out.streams.clone()),
            ("moe_input", out.moe_input.clone()),
            ("moe_inject", out.moe_inject.clone()),
            ("router_logits", out.router_logits.clone()),
            ("expert_weights", out.routing.weights.clone()),
            ("expert_out", out.expert_out.clone()),
            ("shared_expert_out", out.shared_expert_out.clone()),
            ("shared_gate", vec![out.shared_gate]),
            ("moe_out", out.moe_out.clone()),
            ("layer_out", out.layer_out.clone()),
        ];
        let Some(ple) = out.ple.as_ref() else {
            return keys;
        };
        keys.extend([
            ("ple_embedding", ple.embedding.clone()),
            ("ple_key_proj", ple.key_proj.clone()),
            ("ple_key", ple.key.clone()),
            ("ple_value", ple.value.clone()),
            ("ple_query", ple.query.clone()),
            ("ple_gate", ple.gate.clone()),
            ("ple_conv_input", ple.conv_input.clone()),
            ("ple_conv", ple.conv.clone()),
            ("ple_out", ple.out.clone()),
            ("ple_streams", ple.streams.clone()),
        ]);
        keys
    }

    /// Compares every key of the golden file of `layer` with the outputs of the
    /// three tokens, prints the maximum absolute difference and the magnitude
    /// (largest |expected|) of each key, and asserts the tolerance `abs` + `rel`
    /// at the end, so that a failure shows all the numbers. `ngram_rows` and
    /// `expert_ids` must match exactly.
    fn compare_with_golden(
        layer: usize,
        label: &str,
        outputs: &[TokenOutputs],
        abs: f32,
        rel: f32,
    ) {
        let mut golden = Shard::open(&golden_path(layer)).unwrap();
        let has_ple = golden.contains("ngram_rows");
        let mut worst: Vec<(&str, f32, f32, bool)> = Vec::new(); // key, max diff, magnitude, within
        for (i, out) in outputs.iter().enumerate() {
            for (name, actual) in layer_keys(out) {
                let expected = golden.read(name).unwrap().data;
                let expected = &expected[i * actual.len()..][..actual.len()];
                let diff = actual.iter().zip(expected).map(|(a, e)| (a - e).abs());
                let max = diff.clone().fold(0.0_f32, f32::max);
                let magnitude = expected.iter().fold(0.0_f32, |m, e| m.max(e.abs()));
                let within = actual
                    .iter()
                    .zip(expected)
                    .all(|(a, e)| (a - e).abs() <= abs + rel * e.abs());
                match worst.iter_mut().find(|w| w.0 == name) {
                    Some(w) => {
                        w.1 = w.1.max(max);
                        w.2 = w.2.max(magnitude);
                        w.3 &= within;
                    }
                    None => worst.push((name, max, magnitude, within)),
                }
            }
            // Exact: the hashed rows (PLE layers only) and the chosen experts.
            assert_eq!(out.ple.is_some(), has_ple, "{label}: PLE block vs golden");
            if let Some(ple) = &out.ple {
                let rows = golden.read_i64("ngram_rows").unwrap().data;
                assert_eq!(
                    ple.ngram_rows,
                    rows[i * 16..][..16],
                    "{label} token {i} ngram_rows"
                );
            }
            let ids = golden.read("expert_ids").unwrap().data;
            let ids_actual: Vec<f32> = out.routing.experts.iter().map(|&e| e as f32).collect();
            assert_eq!(
                ids_actual,
                ids[i * TOP_K..][..TOP_K],
                "{label} token {i} expert_ids"
            );
        }
        println!("{label}: key, max abs diff, magnitude");
        for (name, max, magnitude, within) in &worst {
            let flag = if *within { "" } else { "  OUT OF TOLERANCE" };
            println!("  {name:18} {max:.3e}  {magnitude:.3e}{flag}");
        }
        let failed: Vec<&str> = worst.iter().filter(|w| !w.3).map(|w| w.0).collect();
        assert!(failed.is_empty(), "{label}: out of tolerance: {failed:?}");
    }

    /// Layer `layer` alone, fed with the golden `layer_out` of the previous
    /// layer, so that only this layer is under test.
    fn check_isolated(layer: usize) {
        if !cache_available(layer) {
            return;
        }
        let input = Shard::open(&golden_path(layer - 1))
            .unwrap()
            .read("layer_out")
            .unwrap()
            .data;
        let mut source = WeightSource::extracts().unwrap();
        let loaded = Layer::load(&mut source, layer).unwrap();
        let mut state = loaded.new_state();
        let state_ref = Shard::open(&golden_path(layer))
            .unwrap()
            .read("state")
            .unwrap()
            .data;
        let state_len = V_HEADS * HEAD_DIM * HEAD_DIM;
        let mut outputs = Vec::new();
        for (i, token) in SKY.into_iter().enumerate() {
            let streams = &input[i * STREAMS * WIDTH..][..STREAMS * WIDTH];
            outputs.push(
                loaded
                    .step(token, streams, &mut state, &mut source)
                    .unwrap(),
            );
            let diff = assert_close(
                &format!("layer {layer} token {i} state"),
                state.attention.memory(),
                &state_ref[i * state_len..][..state_len],
            );
            println!("token {i}: state {diff:.3e}");
        }
        compare_with_golden(
            layer,
            &format!("layer {layer} isolated"),
            &outputs,
            2e-5,
            2e-5,
        );
    }

    /// Layers 0..=`layer` in Rust, each on the output of the previous one;
    /// compares the last.
    fn check_end_to_end(layer: usize) {
        if !cache_available(layer) {
            return;
        }
        let mut source = WeightSource::extracts().unwrap();
        let outputs = crate::model::forward(&mut source, &SKY, layer + 1).unwrap();
        compare_with_golden(
            layer,
            &format!("layer {layer} end to end"),
            &outputs[layer],
            2e-5,
            2e-5,
        );
    }

    #[test]
    fn layer1_isolated_matches_the_oracle() {
        check_isolated(1);
    }

    #[test]
    fn layers_0_and_1_end_to_end_match_the_oracle() {
        check_end_to_end(1);
    }

    #[test]
    fn layer2_isolated_matches_the_oracle() {
        check_isolated(2);
    }

    #[test]
    fn layers_0_to_2_end_to_end_match_the_oracle() {
        check_end_to_end(2);
    }
}
