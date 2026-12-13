//! Mixture-of-experts block of a decoder layer: router, 8 routed experts and the
//! shared expert.
//!
//! Reference: Qwen4MoeTextSparseMoeBlock (Qwen4MoeTextTopKRouter,
//! Qwen4MoeTextExperts, Qwen4MoeTextMLP for the shared expert).
//!
//!   moe_input ─ project (RouterWeights) ─ route ─► expert IDs and weights
//!   moe_input, routing ─ gated_mlp per chosen expert (read on demand) ─► expert_out
//!   moe_input ─ shared_expert (SharedExpertWeights) ─► shared_expert_out, shared_gate
//!   expert_out + shared_gate · shared_expert_out ─► moe_out

use crate::config::WIDTH;
use crate::ops::{project, sigmoid, silu, softmax};
use crate::weights::WeightSource;
use crate::Result;

pub const EXPERTS: usize = 256; // num_experts
pub const TOP_K: usize = 8; // num_experts_per_tok
const MOE_DIM: usize = 512; // moe_intermediate_size = shared_expert_intermediate_size

/// Weights of the MoE router.
pub struct RouterWeights {
    pub gate: Vec<f32>, // [EXPERTS, WIDTH]
}

/// The shared expert, applied to every token, and its sigmoid gate.
pub struct SharedExpertWeights {
    pub gate_proj: Vec<f32>, // [MOE_DIM, WIDTH]
    pub up_proj: Vec<f32>,   // [MOE_DIM, WIDTH]
    pub down_proj: Vec<f32>, // [WIDTH, MOE_DIM]
    pub gate: Vec<f32>,      // [1, WIDTH] shared_expert_gate
}

/// All the weights of one MoE block that are kept in memory, plus the names
/// of the routed expert tensors, which are read on demand.
pub struct MoeWeights {
    pub router: RouterWeights,
    pub shared: SharedExpertWeights,
    gate_up_name: String, // [EXPERTS, 2 · MOE_DIM, WIDTH]
    down_name: String,    // [EXPERTS, WIDTH, MOE_DIM]
}

impl MoeWeights {
    /// `layer_prefix` is the tensor name prefix of the layer, ending with a dot.
    pub fn load(src: &mut WeightSource, layer_prefix: &str) -> Result<Self> {
        let prefix = format!("{layer_prefix}mlp.");
        Ok(Self {
            router: RouterWeights::load(src, &prefix)?,
            shared: SharedExpertWeights::load(src, &prefix)?,
            gate_up_name: format!("{prefix}experts.gate_up_proj"),
            down_name: format!("{prefix}experts.down_proj"),
        })
    }
}

impl RouterWeights {
    pub fn load(src: &mut WeightSource, prefix: &str) -> Result<Self> {
        Ok(Self {
            gate: src.tensor(&format!("{prefix}gate.weight"), &[EXPERTS, WIDTH])?,
        })
    }
}

impl SharedExpertWeights {
    pub fn load(src: &mut WeightSource, prefix: &str) -> Result<Self> {
        Ok(Self {
            gate_proj: src.tensor(
                &format!("{prefix}shared_expert.gate_proj.weight"),
                &[MOE_DIM, WIDTH],
            )?,
            up_proj: src.tensor(
                &format!("{prefix}shared_expert.up_proj.weight"),
                &[MOE_DIM, WIDTH],
            )?,
            down_proj: src.tensor(
                &format!("{prefix}shared_expert.down_proj.weight"),
                &[WIDTH, MOE_DIM],
            )?,
            gate: src.tensor(&format!("{prefix}shared_expert_gate.weight"), &[1, WIDTH])?,
        })
    }
}

/// The experts chosen for one token and how much each one counts.
pub struct Routing {
    pub experts: Vec<usize>, // expert IDs, by descending probability
    pub weights: Vec<f32>,   // same order, renormalized to sum 1
}

/// Reference: Qwen4MoeTextTopKRouter, after the logits. Softmax over all the
/// experts, keep the `k` most probable (ties: lower index first), then divide
/// by their sum (norm_topk_prob) so that the kept weights sum to 1.
pub fn route(logits: &[f32], k: usize) -> Routing {
    let probs = softmax(logits);
    let mut order: Vec<usize> = (0..probs.len()).collect();
    // Stable sort: equal probabilities keep the lower index first.
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
    order.truncate(k);
    let sum: f32 = order.iter().map(|&i| probs[i]).sum();
    Routing {
        weights: order.iter().map(|&i| probs[i] / sum).collect(),
        experts: order,
    }
}

/// Reference: Qwen4MoeTextMLP, and the body of the loop in Qwen4MoeTextExperts.
/// A gated MLP: down · (silu(gate · x) ⊙ (up · x)). `gate` and `up` are
/// [d, x.len()], `down` is [x.len(), d]; the result has x.len() components.
pub fn gated_mlp(gate: &[f32], up: &[f32], down: &[f32], x: &[f32]) -> Vec<f32> {
    assert_eq!(gate.len(), up.len());
    let hidden: Vec<f32> = project(gate, x)
        .iter()
        .zip(project(up, x))
        .map(|(g, u)| silu(*g) * u)
        .collect();
    project(down, &hidden)
}

/// The routed experts for one token: sum over the chosen experts of
/// weight · expert(x). The experts are read from `src` one at a time, only
/// the 8 chosen ones (≈12 MB each in FP32).
/// Keeping them in memory across tokens is a later optimization.
pub fn routed_experts(
    weights: &MoeWeights,
    src: &mut WeightSource,
    routing: &Routing,
    x: &[f32],
) -> Result<Vec<f32>> {
    let mut sum = vec![0.0; WIDTH];
    for (&id, &weight) in routing.experts.iter().zip(&routing.weights) {
        let gate_up = src.slice(&weights.gate_up_name, id, &[2 * MOE_DIM, WIDTH])?;
        let down = src.slice(&weights.down_name, id, &[WIDTH, MOE_DIM])?;
        // gate_up stacks the two matrices: gate = rows 0..MOE_DIM, up = the rest.
        let (gate, up) = gate_up.split_at(MOE_DIM * WIDTH);
        for (s, v) in sum.iter_mut().zip(gated_mlp(gate, up, &down, x)) {
            *s += weight * v;
        }
    }
    Ok(sum)
}

/// What the shared expert contributes: the gated MLP output (before the
/// gate), the gate sigmoid(shared_expert_gate · x), and their product.
pub struct SharedExpert {
    pub out: Vec<f32>,
    pub gate: f32,
    pub gated: Vec<f32>,
}

/// Reference: shared_expert and shared_expert_gate in Qwen4MoeTextSparseMoeBlock.
pub fn shared_expert(w: &SharedExpertWeights, x: &[f32]) -> SharedExpert {
    let out = gated_mlp(&w.gate_proj, &w.up_proj, &w.down_proj, x);
    let gate = sigmoid(project(&w.gate, x)[0]);
    let gated = out.iter().map(|v| gate * v).collect();
    SharedExpert { out, gate, gated }
}

/// Everything the MoE block computes for one token.
pub struct MoeOutputs {
    pub router_logits: Vec<f32>, // [EXPERTS]
    pub routing: Routing,        // top-8 experts and their renormalized weights
    pub expert_out: Vec<f32>,    // [WIDTH], weighted sum of the 8 routed experts
    pub shared: SharedExpert,
    pub moe_out: Vec<f32>, // [WIDTH], expert_out + shared_gate · shared_expert_out
}

/// The whole block for one token: `moe_input` (the hyper connection output)
/// in, `moe_out` and the intermediate results out. `src` provides the routed
/// experts chosen for this token.
pub fn moe_step(
    weights: &MoeWeights,
    src: &mut WeightSource,
    moe_input: &[f32],
) -> Result<MoeOutputs> {
    let router_logits = project(&weights.router.gate, moe_input);
    let routing = route(&router_logits, TOP_K);

    // MoE output: routed experts plus the gated shared expert.
    let expert_out = routed_experts(weights, src, &routing, moe_input)?;
    let shared = shared_expert(&weights.shared, moe_input);
    let moe_out: Vec<f32> = expert_out
        .iter()
        .zip(&shared.gated)
        .map(|(e, s)| e + s)
        .collect();
    Ok(MoeOutputs {
        router_logits,
        routing,
        expert_out,
        shared,
        moe_out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::close;

    #[test]
    fn gated_mlp_on_a_hand_checked_example() {
        // x = [1, 2], hidden size 1 (d = 1).
        // gate = [[1, 0]] -> gate·x = 1; up = [[0, 1]] -> up·x = 2.
        // silu(1) = 1 · sigmoid(1) ≈ 0.7310586; hidden = 0.7310586 · 2 = 1.4621172.
        // down = [[1], [-2]] -> out = [1.4621172, -2.9242344].
        let out = gated_mlp(&[1.0, 0.0], &[0.0, 1.0], &[1.0, -2.0], &[1.0, 2.0]);
        assert!(close(&out, &[1.4621172, -2.9242344]));

        // gate·x = 0 gives silu(0) = 0: the output is zero whatever up and down are.
        let out = gated_mlp(&[1.0, 0.0], &[5.0, 7.0], &[3.0, 4.0], &[0.0, 9.0]);
        assert_eq!(out, [0.0, 0.0]);
    }

    #[test]
    fn route_on_hand_checked_examples() {
        // Logits [0, ln 3, ln 2, ln 3]: exp = [1, 3, 2, 3], sum 9.
        // Probabilities [1/9, 3/9, 2/9, 3/9]. Top 3 by probability:
        // experts 1 and 3 tie at 3/9, the lower index (1) goes first, then
        // expert 2 (2/9). Sum of the kept = 8/9, renormalized: [3/8, 3/8, 2/8].
        let r = route(&[0.0, 3.0_f32.ln(), 2.0_f32.ln(), 3.0_f32.ln()], 3);
        assert_eq!(r.experts, [1, 3, 2]);
        assert!(close(&r.weights, &[0.375, 0.375, 0.25]));

        // Logits [0, ln 2, 0], k = 1: only expert 1 is kept, so its weight is 1.
        let r = route(&[0.0, 2.0_f32.ln(), 0.0], 1);
        assert_eq!(r.experts, [1]);
        assert!(close(&r.weights, &[1.0]));
    }
}
