//! One decoder layer of Qwen4-35B-A3B, from the input streams to the layer
//! output: the composition of the hyper connections, the attention block (linear
//! or full, depending on the layer) and the MoE block.
//!
//! The weight groups follow the branches of the computation:
//!   embedding ─ initial_streams ─► 4 streams
//!   streams ─ ple_step (layer 1 only, see ple.rs) ─► streams + PLE output
//!   streams ─ hyper_mix (MixWeights) ─► mixed, normalized streams
//!   mixed ─ linear attention (linear_attention.rs) or full attention
//!           (full_attention.rs) ─► attn_out
//!   normalized ─ injection_weights ─► inject
//!   streams, attn_out, inject ─ reinject ─► new streams
//!   new streams ─ hyper_mix (mlp_hyper) ─► moe_input, normalized
//!   moe_input ─ MoE block (see moe.rs) ─► moe_out
//!   normalized ─ injection_weights (mlp_hyper) ─► moe_inject
//!   streams, moe_out, moe_inject ─ reinject ─► layer_out

use crate::config::{is_full_attention, LAYERS, PLE_LAYER};
use crate::full_attention::{
    full_attention_step, FullAttentionOutputs, FullAttentionState, FullAttentionWeights,
};
use crate::hyper_connection::{hyper_mix, injection_weights, reinject, HyperConnWeights, HyperMix};
use crate::linear_attention::{
    self, linear_attention_step, LinearAttentionState, LinearAttentionWeights,
};
use crate::moe::{moe_step, MoeWeights, Routing};
use crate::ple::{ple_step, PleOutputs, PleState, PleWeights};
use crate::weights::WeightSource;
use crate::Result;

/// The attention block of a layer: which one depends on the layer index.
pub enum Attention {
    Linear(LinearAttentionWeights),
    Full(FullAttentionWeights),
}

/// The memory of the attention block: the same variant as its weights.
pub enum AttentionState {
    Linear(LinearAttentionState),
    Full(FullAttentionState),
}

/// What the attention block computed for one token: the same variant as its weights.
pub enum AttentionOutputs {
    Linear(linear_attention::AttentionOutputs),
    Full(FullAttentionOutputs),
}

impl AttentionOutputs {
    /// The block output, which both kinds have: [WIDTH].
    pub fn attn_out(&self) -> &[f32] {
        match self {
            Self::Linear(a) => &a.attn_out,
            Self::Full(a) => &a.attn_out,
        }
    }
}

/// A decoder layer with all its weights, except the routed experts and the
/// n-gram table of the PLE (read on demand).
pub struct Layer {
    pub ple: Option<PleWeights>, // only the PLE layer

    pub hyper: HyperConnWeights,
    pub mlp_hyper: HyperConnWeights,
    pub attention: Attention,
    pub moe: MoeWeights,
}

/// What a layer remembers between the tokens of one sequence.
pub struct LayerState {
    pub attention: AttentionState,
    pub ple: Option<PleState>, // only the PLE layer
}

/// Everything a layer computes for one token.
pub struct TokenOutputs {
    pub ple: Option<PleOutputs>,     // only the PLE layer; runs first
    pub mixed: Vec<f32>,             // [WIDTH]
    pub attention: AttentionOutputs, // the intermediate results of the attention block
    pub inject: Vec<f32>,            // [STREAMS], weight of attn_out in each stream
    pub streams: Vec<f32>,           // [STREAMS × WIDTH], the updated streams
    pub moe_input: Vec<f32>,         // [WIDTH], mlp_hyper_connection output
    pub moe_inject: Vec<f32>,        // [STREAMS], weight of the MoE output in each stream
    pub router_logits: Vec<f32>,     // [EXPERTS]
    pub routing: Routing,            // top-8 experts and their renormalized weights
    pub expert_out: Vec<f32>,        // [WIDTH], weighted sum of the 8 routed experts
    pub shared_expert_out: Vec<f32>, // [WIDTH], shared expert before its gate
    pub shared_gate: f32,            // sigmoid(shared_expert_gate · moe_input)
    pub moe_out: Vec<f32>,           // [WIDTH], expert_out + shared_gate · shared_expert_out
    pub layer_out: Vec<f32>,         // [STREAMS × WIDTH], the streams after the whole layer
}

fn check_supported(index: usize) -> Result<()> {
    if index >= LAYERS {
        return Err(format!("layer {index} does not exist: the model has {LAYERS} layers").into());
    }
    Ok(())
}

impl Layer {
    /// Loads layer `index` (0-based). Fails, before reading any weight, for
    /// the layers that do not exist.
    pub fn load(src: &mut WeightSource, index: usize) -> Result<Self> {
        check_supported(index)?;
        let prefix = format!("model.language_model.layers.{index}.");
        Ok(Self {
            ple: (index == PLE_LAYER)
                .then(|| PleWeights::load(src, &prefix))
                .transpose()?,
            hyper: HyperConnWeights::load(src, &format!("{prefix}attn_hyper_connection."))?,
            mlp_hyper: HyperConnWeights::load(src, &format!("{prefix}mlp_hyper_connection."))?,
            attention: if is_full_attention(index) {
                Attention::Full(FullAttentionWeights::load(src, &prefix)?)
            } else {
                Attention::Linear(LinearAttentionWeights::load(src, &prefix)?)
            },
            moe: MoeWeights::load(src, &prefix)?,
        })
    }

    /// The state of a new sequence.
    pub fn new_state(&self) -> LayerState {
        LayerState {
            attention: match self.attention {
                Attention::Linear(_) => AttentionState::Linear(LinearAttentionState::default()),
                Attention::Full(_) => AttentionState::Full(FullAttentionState::default()),
            },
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
        let HyperMix { mixed, normalized } = hyper_mix(streams, &self.hyper.mix);
        let attention = match (&self.attention, &mut state.attention) {
            (Attention::Linear(w), AttentionState::Linear(s)) => {
                AttentionOutputs::Linear(linear_attention_step(w, &mixed, s))
            }
            (Attention::Full(w), AttentionState::Full(s)) => {
                AttentionOutputs::Full(full_attention_step(w, &mixed, s)?)
            }
            _ => return Err("the layer state does not match its attention block".into()),
        };
        let inject = injection_weights(&normalized, &self.hyper);
        let streams = reinject(streams, attention.attn_out(), &inject);

        // MoE side: same gate class on the new streams.
        let HyperMix {
            mixed: moe_input,
            normalized: moe_normalized,
        } = hyper_mix(&streams, &self.mlp_hyper.mix);
        let moe_inject = injection_weights(&moe_normalized, &self.mlp_hyper);
        let moe = moe_step(&self.moe, src, &moe_input)?;
        let layer_out = reinject(&streams, &moe.moe_out, &moe_inject);

        Ok(TokenOutputs {
            ple,
            mixed,
            attention,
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
    use crate::config::{ATTN_HEADS, STREAMS, WIDTH};
    use crate::head::{run_head, HeadOutputs, TOP, VOCAB};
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
    fn a_layer_that_does_not_exist_is_refused_before_loading_any_weight() {
        // The check comes before any tensor is read: layer 40 has no weights
        // anywhere, so a failure other than the expected message would show
        // up here.
        let mut source = WeightSource::extracts().unwrap();
        let message = Layer::load(&mut source, 40).err().unwrap().to_string();
        assert!(message.contains("layer 40 does not exist"), "{message}");
    }

    /// The outputs of the linear attention block of a token (the tests of
    /// layers 0-2 look at them).
    fn linear(out: &TokenOutputs) -> &linear_attention::AttentionOutputs {
        match &out.attention {
            AttentionOutputs::Linear(a) => a,
            AttentionOutputs::Full(_) => panic!("expected a linear attention layer"),
        }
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
                match &state.attention {
                    AttentionState::Linear(attention) => attention.memory(),
                    AttentionState::Full(_) => unreachable!("layer 0 is linear"),
                },
                &state_ref[i * state_len..(i + 1) * state_len],
            );
            let out_diff = assert_close(
                &format!("token {i} core_attn_out"),
                &linear(&out).core_attn_out,
                &out_ref[i * out_len..(i + 1) * out_len],
            );
            let z_diff = assert_close(
                &format!("token {i} z"),
                &linear(&out).z,
                &z_ref[i * V_DIM..][..V_DIM],
            );
            let attn_diff = assert_close(
                &format!("token {i} attn_out"),
                out.attention.attn_out(),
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
        if !golden_path(layer).exists() {
            println!("SKIPPED: no golden file for layer {layer}, run tools/prepare_layer.py {layer}");
            return false;
        }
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
    /// named like the tensors of data/golden_sky_layer{k}.safetensors. The
    /// attention keys depend on the kind of layer and the PLE keys are present
    /// only for layers with a PLE block. Two keys are not here: `attn_weights`
    /// (full attention, see `compare_with_golden`) and `state` (linear
    /// attention, compared by the callers).
    fn layer_keys(out: &TokenOutputs) -> Vec<(&'static str, Vec<f32>)> {
        let flat = |heads: &[Vec<f32>]| heads.concat();
        let mut keys = vec![("mixed", out.mixed.clone())];
        match &out.attention {
            AttentionOutputs::Linear(a) => keys.extend([
                ("query", a.query.clone()),
                ("key", a.key.clone()),
                ("value", a.value.clone()),
                ("query_heads", flat(&a.query_heads)),
                ("key_heads", flat(&a.key_heads)),
                ("log_decay", a.gates.log_decay.clone()),
                ("decay", a.gates.decay.clone()),
                ("beta", a.gates.beta.clone()),
                ("core_attn_out", a.core_attn_out.clone()),
                ("z", a.z.clone()),
                ("attn_out", a.attn_out.clone()),
            ]),
            AttentionOutputs::Full(a) => keys.extend([
                ("q_proj_query", a.q_proj_query.clone()),
                ("gate", a.gate.clone()),
                ("query", a.query.clone()),
                ("key", a.key.clone()),
                ("value", a.value.clone()),
                ("query_rope", a.query_rope.clone()),
                ("key_rope", a.key_rope.clone()),
                ("core_attn_out", a.core_attn_out.clone()),
                ("gated", a.gated.clone()),
                ("attn_out", a.attn_out.clone()),
            ]),
        }
        keys.extend([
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
        ]);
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

    /// The golden attention weights of token `i`: the golden tensor is
    /// [ATTN_HEADS][seq][seq] with zeros above the diagonal; this is
    /// [ATTN_HEADS][i + 1], flattened like `FullAttentionOutputs::attn_weights.concat()`.
    fn golden_attn_weights(golden: &mut Shard, seq: usize, i: usize) -> Vec<f32> {
        let data = golden.read("attn_weights").unwrap().data;
        (0..ATTN_HEADS)
            .flat_map(|h| data[(h * seq + i) * seq..][..i + 1].to_vec())
            .collect()
    }

    // --- Tolerance ------------------------------------------------------------
    //
    // A key passes when, over the whole golden tensor (the three tokens),
    //
    //   |a - e| <= ATOL * max(1, max|e|) + RTOL * |e|     for every element, and
    //   ||a - e|| / ||e|| <= REL_NORM.
    //
    // Why the absolute part scales with the tensor: every output is a chain of
    // FP32 dot products over 2048-8192 terms, whose result depends on the
    // summation order by a few ulps *of the magnitude of the terms*, not of
    // the result. In the deep layers the residual streams grow to ~40, so the
    // noise grows with them. Measured: layer by layer, fed with exact oracle
    // inputs, 35 of 36 layers (4..39) passed a fixed 2e-5 + 2e-5|e|, while
    // layer 35 failed on its very first op (`mixed`, 3.5e-5 with max|e| 4.9).
    // End to end over 40 layers the relative error is flat at ~2.5e-6 and the
    // max absolute error reaches 8.4e-5 only because the values are ~40.
    // Routing (`expert_ids`), `ngram_rows` and the indexer selection stay
    // exact: they are discrete decisions, not noise.
    // REL_NORM: the worst measured case is layer 35 `attn_out`, 1.02e-5
    // isolated and 1.25e-5 end to end: a small tensor (max|e| 0.98) summed
    // from larger terms, so its relative error is the largest. A real bug
    // gives errors of 1e-3 and more, far above this limit.
    //
    // The two criteria have different jobs. REL_NORM is the sharp one: a
    // wrong head, sign or index changes ||a - e|| / ||e|| by 1e-3 or more.
    // The element-wise bound catches a few wrong elements that the norm of
    // a large tensor would dilute; it sits above the worst element-wise
    // noise measured (layer 35 `attn_out`, 4.9e-5 on values below 1).
    const ATOL: f64 = 1e-4;
    const RTOL: f64 = 1e-4;
    const REL_NORM: f64 = 2e-5;

    /// Running comparison of one key against its golden tensor, accumulated
    /// over the tokens (and so over the whole tensor).
    struct KeyStats {
        name: &'static str,
        max_diff: f64,
        magnitude: f64, // max |expected|
        /// max over the elements of |a - e| - RTOL * |e|; the element-wise
        /// criterion holds iff this is <= ATOL * max(1, magnitude).
        excess: f64,
        sq_diff: f64,
        sq_expected: f64,
    }

    impl KeyStats {
        fn new(name: &'static str) -> Self {
            KeyStats {
                name,
                max_diff: 0.0,
                magnitude: 0.0,
                excess: f64::NEG_INFINITY,
                sq_diff: 0.0,
                sq_expected: 0.0,
            }
        }

        fn add(&mut self, actual: &[f32], expected: &[f32]) {
            assert_eq!(actual.len(), expected.len(), "{}: length", self.name);
            for (&a, &e) in actual.iter().zip(expected) {
                // f64 so that the accumulation adds no noise of its own.
                let (a, e) = (f64::from(a), f64::from(e));
                let diff = (a - e).abs();
                self.max_diff = self.max_diff.max(diff);
                self.magnitude = self.magnitude.max(e.abs());
                self.excess = self.excess.max(diff - RTOL * e.abs());
                self.sq_diff += diff * diff;
                self.sq_expected += e * e;
            }
        }

        fn rel_norm(&self) -> f64 {
            if self.sq_expected > 0.0 {
                (self.sq_diff / self.sq_expected).sqrt()
            } else {
                self.sq_diff.sqrt()
            }
        }

        fn passes(&self) -> bool {
            self.excess <= ATOL * self.magnitude.max(1.0) && self.rel_norm() <= REL_NORM
        }
    }

    /// The result of comparing one layer with its golden file.
    struct Report {
        label: String,
        keys: Vec<KeyStats>,
        /// Exact checks that failed (expert_ids, ngram_rows, selection).
        exact_failures: Vec<String>,
    }

    impl Report {
        fn failing_keys(&self) -> Vec<&'static str> {
            self.keys.iter().filter(|k| !k.passes()).map(|k| k.name).collect()
        }

        fn is_ok(&self) -> bool {
            self.exact_failures.is_empty() && self.failing_keys().is_empty()
        }

        /// The key with the largest relative error norm.
        fn worst(&self) -> &KeyStats {
            self.keys
                .iter()
                .max_by(|a, b| a.rel_norm().total_cmp(&b.rel_norm()))
                .unwrap()
        }

        /// One line: the worst relative error and what failed.
        fn summary(&self) -> String {
            let worst = self.worst();
            let status = if self.is_ok() {
                "ok".to_string()
            } else {
                format!(
                    "FAILED keys {:?} exact {:?}",
                    self.failing_keys(),
                    self.exact_failures
                )
            };
            format!(
                "{}: worst rel {:.2e} ({}), max abs {:.2e}, {status}",
                self.label,
                worst.rel_norm(),
                worst.name,
                self.keys.iter().map(|k| k.max_diff).fold(0.0, f64::max),
            )
        }

        /// The full table, printed for the layers that fail.
        fn print_table(&self) {
            println!("{}: key, max abs diff, magnitude, rel norm", self.label);
            for k in &self.keys {
                let flag = if k.passes() { "" } else { "  OUT OF TOLERANCE" };
                println!(
                    "  {:18} {:.3e}  {:.3e}  {:.3e}{flag}",
                    k.name,
                    k.max_diff,
                    k.magnitude,
                    k.rel_norm()
                );
            }
        }
    }

    /// Compares every key of the golden file of `layer` with the outputs of
    /// the three tokens. Nothing panics on a mismatch: the caller collects the
    /// reports of many layers and asserts once at the end. `ngram_rows`,
    /// `expert_ids` and the indexer selection must match exactly.
    fn compare_with_golden(layer: usize, label: &str, outputs: &[TokenOutputs]) -> Report {
        let mut golden = Shard::open(&golden_path(layer)).unwrap();
        let has_ple = golden.contains("ngram_rows");
        let seq = outputs.len();
        let mut report = Report {
            label: label.to_string(),
            keys: Vec::new(),
            exact_failures: Vec::new(),
        };
        for (i, out) in outputs.iter().enumerate() {
            let mut keys = layer_keys(out);
            if let AttentionOutputs::Full(a) = &out.attention {
                keys.push(("attn_weights", a.attn_weights.concat()));
            }
            for (name, actual) in keys {
                let expected = if name == "attn_weights" {
                    golden_attn_weights(&mut golden, seq, i)
                } else {
                    let all = golden.read(name).unwrap().data;
                    all[i * actual.len()..][..actual.len()].to_vec()
                };
                let position = match report.keys.iter().position(|k| k.name == name) {
                    Some(p) => p,
                    None => {
                        report.keys.push(KeyStats::new(name));
                        report.keys.len() - 1
                    }
                };
                report.keys[position].add(&actual, &expected);
            }
            // Exact: the hashed rows (PLE layers only) and the chosen experts.
            if out.ple.is_some() != has_ple {
                report.exact_failures.push(format!("token {i} PLE block vs golden"));
            }
            if let Some(ple) = &out.ple {
                let rows = golden.read_i64("ngram_rows").unwrap().data;
                if ple.ngram_rows != rows[i * 16..][..16] {
                    report.exact_failures.push(format!("token {i} ngram_rows"));
                }
            }
            if golden.contains("indexer_selection") {
                // The indexer is not implemented: Rust attends to the causal
                // selection (query i sees exactly 0..=i); the oracle's
                // indexer must have selected the same tokens, -1 elsewhere.
                let selection = golden.read_i64("indexer_selection").unwrap();
                let slots = selection.shape[1];
                let row = &selection.data[i * slots..][..slots];
                // The oracle lists the selected positions in score order, so
                // sort them before comparing; the unused slots hold -1.
                let mut seen: Vec<i64> = row.iter().copied().filter(|&p| p >= 0).collect();
                seen.sort_unstable();
                let unused_ok = row.iter().filter(|&&p| p < 0).all(|&p| p == -1);
                if seen != (0..=i as i64).collect::<Vec<_>>() || !unused_ok {
                    report.exact_failures.push(format!("token {i} selection"));
                }
            }
            let ids = golden.read("expert_ids").unwrap().data;
            let ids_actual: Vec<f32> = out.routing.experts.iter().map(|&e| e as f32).collect();
            if ids_actual != ids[i * TOP_K..][..TOP_K] {
                report.exact_failures.push(format!("token {i} expert_ids"));
            }
        }
        report
    }

    /// Layer `layer` alone, fed with the golden `layer_out` of the previous
    /// layer, so that only this layer is under test.
    fn check_isolated(layer: usize) -> Report {
        let input = Shard::open(&golden_path(layer - 1))
            .unwrap()
            .read("layer_out")
            .unwrap()
            .data;
        let mut source = WeightSource::extracts().unwrap();
        let loaded = Layer::load(&mut source, layer).unwrap();
        let mut state = loaded.new_state();
        // The linear attention memory is in the golden file; the KV cache of
        // full attention is covered by the key_rope and value keys.
        let mut golden = Shard::open(&golden_path(layer)).unwrap();
        let state_ref = if golden.contains("state") {
            golden.read("state").unwrap().data
        } else {
            Vec::new()
        };
        let state_len = V_HEADS * HEAD_DIM * HEAD_DIM;
        let mut state_stats = KeyStats::new("state");
        let mut outputs = Vec::new();
        for (i, token) in SKY.into_iter().enumerate() {
            let streams = &input[i * STREAMS * WIDTH..][..STREAMS * WIDTH];
            outputs.push(
                loaded
                    .step(token, streams, &mut state, &mut source)
                    .unwrap(),
            );
            if let AttentionState::Linear(attention) = &state.attention {
                state_stats.add(attention.memory(), &state_ref[i * state_len..][..state_len]);
            }
        }
        let mut report = compare_with_golden(layer, &format!("layer {layer:2} isolated"), &outputs);
        if state_stats.sq_expected > 0.0 {
            report.keys.push(state_stats);
        }
        report
    }

    #[test]
    fn every_prepared_layer_isolated_matches_the_oracle() {
        // Policy: layers whose files are missing (or whose predecessor's
        // golden is missing) are skipped, the others are all checked, so one
        // run shows every failing layer.
        let mut failures = Vec::new();
        let mut checked = 0;
        for layer in 1..LAYERS {
            if !cache_available(layer) || !golden_path(layer - 1).exists() {
                continue;
            }
            let report = check_isolated(layer);
            println!("{}", report.summary());
            if !report.is_ok() {
                report.print_table();
                failures.push(layer);
            }
            checked += 1;
        }
        println!("isolated: {checked} layers checked");
        assert!(failures.is_empty(), "isolated layers failing the oracle: {failures:?}");
    }

    // --- The model head against the oracle ----------------------------------

    fn head_golden_path() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("data/golden_sky_head.safetensors")
    }

    /// The head data (golden file and the two cache extracts) is not
    /// versioned, like that of the layers: without it the tests skip.
    fn head_available() -> bool {
        let cache = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/cache");
        let present = head_golden_path().exists()
            && ["head", "lm_head"]
                .iter()
                .all(|name| cache.join(format!("{name}.safetensors")).exists());
        if !present {
            println!("SKIPPED: the head data is missing, run tools/prepare_head.py");
        }
        present
    }

    /// Compares hidden, logits and top_logits with the golden file within the
    /// usual tolerance; top_ids and the argmax must match exactly. Also prints
    /// the gaps between adjacent logits of the top 10: an exact top-10 check
    /// is only as robust as the smallest gap is large compared with the error.
    fn compare_head(label: &str, heads: &[HeadOutputs]) -> Report {
        let mut golden = Shard::open(&head_golden_path()).unwrap();
        let mut report = Report {
            label: label.to_string(),
            keys: vec![
                KeyStats::new("hidden"),
                KeyStats::new("logits"),
                KeyStats::new("top_logits"),
            ],
            exact_failures: Vec::new(),
        };
        let hidden = golden.read("hidden").unwrap().data;
        let logits = golden.read("logits").unwrap().data;
        let top_logits = golden.read("top_logits").unwrap().data;
        let top_ids = golden.read_i64("top_ids").unwrap().data;
        for (i, head) in heads.iter().enumerate() {
            report.keys[0].add(&head.hidden, &hidden[i * WIDTH..][..WIDTH]);
            report.keys[1].add(&head.logits, &logits[i * VOCAB..][..VOCAB]);
            report.keys[2].add(&head.top_logits, &top_logits[i * TOP..][..TOP]);
            let expected = &top_ids[i * TOP..][..TOP];
            let actual: Vec<i64> = head.top_ids.iter().map(|&t| t as i64).collect();
            if actual != expected {
                report.exact_failures.push(format!("position {i} top_ids {actual:?} vs {expected:?}"));
            }
            if head.next_token() as i64 != expected[0] {
                report.exact_failures.push(format!("position {i} argmax"));
            }
            let gaps = top_logits[i * TOP..][..TOP].windows(2).map(|w| w[0] - w[1]);
            println!(
                "{label}: position {i} argmax {} (golden {}), smallest gap in the top {TOP}: {:.3e}",
                head.next_token(),
                expected[0],
                gaps.fold(f32::INFINITY, f32::min)
            );
        }
        report
    }

    /// The head alone, fed with the golden `layer_out` of layer 39.
    #[test]
    fn head_isolated_matches_the_oracle() {
        if !head_available() || !golden_path(LAYERS - 1).exists() {
            return;
        }
        let input = Shard::open(&golden_path(LAYERS - 1))
            .unwrap()
            .read("layer_out")
            .unwrap()
            .data;
        let streams: Vec<Vec<f32>> = input.chunks_exact(STREAMS * WIDTH).map(<[f32]>::to_vec).collect();
        let mut source = WeightSource::extracts().unwrap();
        let heads = run_head(&mut source, &streams).unwrap();
        let report = compare_head("head isolated", &heads);
        println!("{}", report.summary());
        report.print_table();
        assert!(report.is_ok(), "{}", report.summary());
        // The oracle's answer for "the sky is".
        assert_eq!(heads[2].next_token(), 279);
    }

    #[test]
    fn all_prepared_layers_end_to_end_match_the_oracle() {
        // One forward pass over layers 0..=K, K being the deepest layer such
        // that all of 1..=K are prepared (the pass cannot skip a layer), then
        // every layer's outputs are compared with its golden. A single pass is
        // O(N), instead of one pass per layer (O(N^2)).
        let mut deepest = 0;
        while deepest + 1 < LAYERS && cache_available(deepest + 1) {
            deepest += 1;
        }
        if deepest == 0 {
            return;
        }
        let mut source = WeightSource::extracts().unwrap();
        let outputs = crate::model::forward(&mut source, &SKY, deepest + 1).unwrap();
        let mut failures = Vec::new();
        for (layer, layer_outputs) in outputs.iter().enumerate() {
            let report = compare_with_golden(layer, &format!("layer {layer:2} end to end"), layer_outputs);
            println!("{}", report.summary());
            if !report.is_ok() {
                report.print_table();
                failures.push(layer);
            }
        }
        assert!(failures.is_empty(), "end-to-end layers failing the oracle: {failures:?}");

        // With all 40 layers, the head runs on our own output of the last one.
        if deepest == LAYERS - 1 && head_available() {
            let streams: Vec<Vec<f32>> = outputs[deepest]
                .iter()
                .map(|out| out.layer_out.clone())
                .collect();
            let heads = run_head(&mut source, &streams).unwrap();
            let report = compare_head("head end to end", &heads);
            println!("{}", report.summary());
            report.print_table();
            assert!(report.is_ok(), "{}", report.summary());
        }
    }
}
