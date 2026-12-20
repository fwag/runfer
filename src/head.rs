//! The model head: from the four streams of the last layer to the logits.
//!
//!   streams (output of layer 39) ─ final_mix (MixWeights) ─► hidden [WIDTH]
//!   hidden ─ lm_head ─► logits [VOCAB], one score per token of the vocabulary
//!   logits ─ top_k ─► the most likely next tokens
//!
//! The final mixer is Qwen4MoeTextGatedResidual with `use_combine=False`: it is
//! exactly the `mixed` output of `hyper_mix` and has no block_inject weight.
//! There is no final norm: the mix is already normalized by its hc_norm.
//! `lm_head` is not tied to the embedding table.

use crate::config::{STREAMS, WIDTH};
use crate::hyper_connection::{hyper_mix, MixWeights};
use crate::ops::project;
use crate::weights::WeightSource;
use crate::Result;

pub const VOCAB: usize = 248_320; // vocab_size
/// How many tokens `top_k` reports (the golden file keeps the top 10).
pub const TOP: usize = 10;
/// Rows of lm_head read at a time. A chunk is 16384 × 2048 × 4 bytes = 128 MB in
/// FP32, while the whole matrix would be 2 GB (1 GB in BF16 on disk).
const CHUNK_ROWS: usize = 16_384;

const LM_HEAD: &str = "lm_head.weight";
const MIXER_PREFIX: &str = "model.language_model.hyper_connection_mixer.";

/// The weights of the final mixer. `lm_head` is not here: it is too big to
/// keep, and `logits` reads it chunk by chunk.
pub struct HeadWeights {
    pub mixer: MixWeights,
}

impl HeadWeights {
    pub fn load(src: &mut WeightSource) -> Result<Self> {
        Ok(Self {
            mixer: MixWeights::load(src, MIXER_PREFIX)?,
        })
    }
}

/// What the head computes for one position.
pub struct HeadOutputs {
    pub hidden: Vec<f32>,     // [WIDTH]
    pub logits: Vec<f32>,     // [VOCAB]
    pub top_ids: Vec<usize>,  // [TOP], by descending logit
    pub top_logits: Vec<f32>, // [TOP]
}

impl HeadOutputs {
    /// The most likely next token (greedy decoding: no sampling).
    pub fn next_token(&self) -> usize {
        self.top_ids[0]
    }
}

/// The input of the head for one position: the four streams [STREAMS × WIDTH]
/// combined into one vector [WIDTH].
pub fn final_mix(w: &HeadWeights, streams: &[f32]) -> Vec<f32> {
    hyper_mix(streams, &w.mixer).mixed
}

/// Runs the head on the streams of the last layer, one entry per position.
/// lm_head is read once for all the positions, in chunks of rows.
pub fn run_head(src: &mut WeightSource, streams: &[Vec<f32>]) -> Result<Vec<HeadOutputs>> {
    assert!(streams.iter().all(|s| s.len() == STREAMS * WIDTH));
    let weights = HeadWeights::load(src)?;
    let hidden: Vec<Vec<f32>> = streams.iter().map(|s| final_mix(&weights, s)).collect();
    let logits = chunked_logits(&hidden, VOCAB, CHUNK_ROWS, |start, count| {
        src.rows(LM_HEAD, start, count, WIDTH)
    })?;
    Ok(hidden
        .into_iter()
        .zip(logits)
        .map(|(hidden, logits)| {
            let (top_ids, top_logits) = top_k(&logits, TOP);
            HeadOutputs {
                hidden,
                logits,
                top_ids,
                top_logits,
            }
        })
        .collect())
}

/// logits[p][v] = lm_head[v] · hidden[p] for every position p and row v of
/// the matrix, which has `vocab` rows. The matrix is never in memory as a
/// whole: `read_rows(start, count)` returns `count` rows from row `start`
/// (row-major), and every chunk is applied to the hidden vectors of all the
/// positions before the next one is read. The result does not depend on the
/// chunk size: each logit is the same dot product, whatever chunk holds its row.
fn chunked_logits(
    hidden: &[Vec<f32>],
    vocab: usize,
    chunk: usize,
    mut read_rows: impl FnMut(usize, usize) -> Result<Vec<f32>>,
) -> Result<Vec<Vec<f32>>> {
    let mut logits = vec![Vec::with_capacity(vocab); hidden.len()];
    for start in (0..vocab).step_by(chunk) {
        let rows = read_rows(start, chunk.min(vocab - start))?;
        for (h, out) in hidden.iter().zip(&mut logits) {
            out.extend(project(&rows, h));
        }
    }
    Ok(logits)
}

/// The `k` largest values with their indices, by descending value. Equal values
/// keep the lower index first (the sort is stable); torch.topk leaves the order
/// of ties unspecified, so on an exact tie the oracle may differ. NaN is not
/// handled: it would sort as the largest value.
pub fn top_k(values: &[f32], k: usize) -> (Vec<usize>, Vec<f32>) {
    let mut ids: Vec<usize> = (0..values.len()).collect();
    ids.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    ids.truncate(k);
    let top = ids.iter().map(|&i| values[i]).collect();
    (ids, top)
}

/// One candidate for the next token.
pub struct Candidate {
    pub id: usize,
    pub logit: f32,
    /// Probability: softmax of the logits over the whole vocabulary.
    pub prob: f64,
}

/// The `n` most likely next tokens with their probabilities. The softmax is
/// computed in f64 (a sum of 248320 terms) and subtracts the maximum logit,
/// which is `top_logits[0]`, so that exp cannot overflow.
pub fn top_candidates(logits: &[f32], n: usize) -> Vec<Candidate> {
    let (ids, top) = top_k(logits, n);
    let max = top[0] as f64;
    let sum: f64 = logits.iter().map(|&l| (l as f64 - max).exp()).sum();
    ids.into_iter()
        .zip(top)
        .map(|(id, logit)| Candidate {
            id,
            logit,
            prob: (logit as f64 - max).exp() / sum,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidates_have_softmax_probabilities() {
        // exp(0) : exp(-1) : exp(-2) : exp(-3), the sum is 1.5532...
        let c = top_candidates(&[-2.0, 0.0, -3.0, -1.0], 3);
        assert_eq!(c.iter().map(|c| c.id).collect::<Vec<_>>(), [1, 3, 0]);
        let sum = 1.0 + (-1.0f64).exp() + (-2.0f64).exp() + (-3.0f64).exp();
        assert!((c[0].prob - 1.0 / sum).abs() < 1e-12);
        assert!((c[1].prob - (-1.0f64).exp() / sum).abs() < 1e-12);
        // Large logits do not overflow.
        assert!((top_candidates(&[1000.0, 1000.0], 1)[0].prob - 0.5).abs() < 1e-12);
    }

    #[test]
    fn top_k_is_descending_and_ties_keep_the_lower_id() {
        let values = [0.5, 3.0, -1.0, 3.0, 2.0, 3.0];
        let (ids, top) = top_k(&values, 4);
        assert_eq!(ids, [1, 3, 5, 4]);
        assert_eq!(top, [3.0, 3.0, 3.0, 2.0]);
        // k larger than the input returns everything.
        assert_eq!(top_k(&[1.0, 2.0], 5).0, [1, 0]);
    }

    #[test]
    fn chunking_does_not_change_the_logits() {
        // A 7 × 3 matrix with simple values and two hidden vectors.
        let (vocab, cols) = (7, 3);
        let matrix: Vec<f32> = (0..vocab * cols).map(|i| (i as f32) * 0.25 - 2.0).collect();
        let hidden = vec![vec![1.0, -2.0, 0.5], vec![0.0, 1.0, 3.0]];
        let run = |chunk: usize, reads: &mut Vec<(usize, usize)>| {
            chunked_logits(&hidden, vocab, chunk, |start, count| {
                reads.push((start, count));
                Ok(matrix[start * cols..][..count * cols].to_vec())
            })
            .unwrap()
        };
        let (mut whole_reads, mut chunk_reads) = (Vec::new(), Vec::new());
        let whole = run(100, &mut whole_reads);
        let chunked = run(3, &mut chunk_reads);
        assert_eq!(whole, chunked);
        // The matrix is read once: chunks of 3, 3 and the 1 row left.
        assert_eq!(whole_reads, [(0, 7)]);
        assert_eq!(chunk_reads, [(0, 3), (3, 3), (6, 1)]);
        // Row 2 of the matrix is [-0.5, -0.25, 0.0]: · [1, -2, 0.5] = 0, · [0, 1, 3] = -0.25.
        assert_eq!(whole[0][2], 0.0);
        assert_eq!(whole[1][2], -0.25);
    }
}
