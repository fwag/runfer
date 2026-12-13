//! Elementary operations, independent of the model.

/// Matrix-vector product. `matrix` is row-major with rows as long as
/// `input`: the output has one component per row.
pub fn project(matrix: &[f32], input: &[f32]) -> Vec<f32> {
    matrix
        .chunks_exact(input.len())
        .map(|row| row.iter().zip(input).map(|(w, x)| w * x).sum())
        .collect()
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
