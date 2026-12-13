//! Elementary operations, independent of the model.

/// Matrix-vector product. `matrix` is row-major with rows as long as
/// `input`: the output has one component per row.
pub fn project(matrix: &[f32], input: &[f32]) -> Vec<f32> {
    matrix
        .chunks_exact(input.len())
        .map(|row| row.iter().zip(input).map(|(w, x)| w * x).sum())
        .collect()
}

/// RMS norm over consecutive groups of `group` components, each with its own
/// rms, scaled by `(1 + weight)` (Qwen4MoeTextRMSNorm with `group_size`). The
/// hc_norm of the hyper connections (4 groups of WIDTH) and the three norms
/// of the PLE are this operation.
pub fn group_rms_norm(x: &[f32], weight: &[f32], group: usize, eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), weight.len());
    assert_eq!(x.len() % group, 0);
    let mut out = Vec::with_capacity(x.len());
    for (values, weights) in x.chunks_exact(group).zip(weight.chunks_exact(group)) {
        let rms = (values.iter().map(|v| v * v).sum::<f32>() / group as f32 + eps).sqrt();
        out.extend(
            values
                .iter()
                .zip(weights)
                .map(|(v, w)| (v / rms) * (1.0 + w)),
        );
    }
    out
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// SiLU (swish): x * sigmoid(x).
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Softmax: exp(x_i - max) / sum_j exp(x_j - max). Subtracting the maximum does
/// not change the result (it cancels in the ratio) but keeps every exponent
/// <= 0, so exp cannot overflow.
pub fn softmax(x: &[f32]) -> Vec<f32> {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = x.iter().map(|v| (v - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|e| e / sum).collect()
}

/// log(1 + e^x) without overflow: for large x, e^x would become infinite.
pub fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_on_hand_checked_examples() {
        // [0, 0]: equal probabilities.
        assert_eq!(softmax(&[0.0, 0.0]), [0.5, 0.5]);
        // [0, ln 3]: exp = [1, 3], sum 4, so [0.25, 0.75].
        let p = softmax(&[0.0, 3.0_f32.ln()]);
        assert!((p[0] - 0.25).abs() < 1e-6 && (p[1] - 0.75).abs() < 1e-6);
        // No overflow: exp(1000) alone would be inf; after subtracting the
        // max the exponents are [0, -1000], so the result is [1, 0].
        assert_eq!(softmax(&[1000.0, 0.0]), [1.0, 0.0]);
        assert_eq!(softmax(&[1000.0, 1000.0]), [0.5, 0.5]);
    }

    #[test]
    fn group_rms_norm_normalizes_each_group_on_its_own() {
        // Groups [3, 4] (rms sqrt((9 + 16) / 2) = sqrt(12.5) with eps 0) and
        // [0, 0] (rms 0: 0 / 0 is NaN without eps, 0 with eps 1). Weights
        // [1, 0 | 0, 0]: scale 2 on the first component, 1 elsewhere.
        let x = [3.0, 4.0, 0.0, 0.0];
        let out = group_rms_norm(&x, &[1.0, 0.0, 0.0, 0.0], 2, 0.0);
        let rms = (12.5_f32).sqrt();
        assert!((out[0] - 2.0 * 3.0 / rms).abs() < 1e-6);
        assert!((out[1] - 4.0 / rms).abs() < 1e-6);
        assert!(out[2].is_nan() && out[3].is_nan()); // 0 / 0 without eps
        let out = group_rms_norm(&x, &[0.0; 4], 2, 1.0);
        assert!((out[0] - 3.0 / (13.5_f32).sqrt()).abs() < 1e-6);
        assert_eq!(out[2..], [0.0, 0.0]);
    }

    #[test]
    fn silu_on_hand_checked_values() {
        // silu(0) = 0. silu(ln 3) = ln 3 * 3/4 (sigmoid(ln 3) = 3/(1+3)).
        // silu(-ln 3) = -ln 3 * 1/4. For large x it tends to x, for very
        // negative x to 0.
        assert_eq!(silu(0.0), 0.0);
        let l = 3.0_f32.ln();
        assert!((silu(l) - 0.75 * l).abs() < 1e-6);
        assert!((silu(-l) + 0.25 * l).abs() < 1e-6);
        assert!((silu(20.0) - 20.0).abs() < 1e-5);
        assert!(silu(-20.0).abs() < 1e-6);
    }

    #[test]
    fn softplus_matches_definition_and_stays_finite() {
        for x in [-30.0_f32, -2.0, 0.0, 0.5, 3.0] {
            assert!((softplus(x) - (1.0 + x.exp()).ln()).abs() < 1e-6);
        }
        assert_eq!(softplus(1000.0), 1000.0); // the direct formula would give inf
    }
}
