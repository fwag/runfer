//! The whole forward pass, layer by layer.

use crate::config::WIDTH;
use crate::hyper_connection::initial_streams;
use crate::layer::{Layer, TokenOutputs};
use crate::linear_attention::LinearAttentionState;
use crate::weights::WeightSource;
use crate::Result;

/// Runs `tokens` through the first `layers` layers and returns the outputs of
/// every layer: the outer vector is indexed by layer, the inner one by token.
///
/// The order is layer-major: each layer processes all the tokens before the
/// next layer is loaded, and the layer is dropped before that. Only one
/// layer's weights are in memory at a time, which matters because the VM has
/// 7 GB of RAM and the 40 layers do not fit in FP32.
pub fn forward(
    src: &mut WeightSource,
    tokens: &[usize],
    layers: usize,
) -> Result<Vec<Vec<TokenOutputs>>> {
    let mut streams = Vec::with_capacity(tokens.len());
    for &token in tokens {
        streams.push(initial_streams(&src.embedding(token, WIDTH)?));
    }

    let mut all_outputs = Vec::with_capacity(layers);
    for index in 0..layers {
        let layer = Layer::load(src, index)?;
        // One state per layer and sequence: the convolution history crosses positions.
        let mut state = LinearAttentionState::default();
        let mut outputs = Vec::with_capacity(tokens.len());
        for stream in &mut streams {
            let out = layer.step(stream, &mut state, src)?;
            stream.clone_from(&out.layer_out);
            outputs.push(out);
        }
        all_outputs.push(outputs);
    }
    Ok(all_outputs)
}
