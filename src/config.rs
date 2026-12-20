//! Model-wide constants shared by several modules, from the official config
//! (data/config.json, text_config). Constants used by a single component live
//! in that component's module.

pub const WIDTH: usize = 2048; // hidden_size
pub const STREAMS: usize = 4; // hc_count
pub const RMS_NORM_EPS: f32 = 1e-6;
pub const LAYERS: usize = 40; // num_hidden_layers
pub const FULL_ATTENTION_INTERVAL: usize = 4; // full_attention_interval

// Full attention (layers 3, 7, ..., 39), config names in the comments.
pub const ATTN_HEADS: usize = 16; // num_attention_heads
pub const KV_HEADS: usize = 2; // num_key_value_heads
pub const ATTN_HEAD_DIM: usize = 256; // head_dim
pub const ROPE_THETA: f32 = 1e7; // rope_parameters.rope_theta
/// Dimensions of each head that RoPE rotates: head_dim × partial_rotary_factor
/// (0.25) = 64. The other 192 dimensions are left untouched.
pub const ROTARY_DIM: usize = 64;
/// indexer_budget: the QSA indexer keeps at most this many tokens. Up to this
/// length it selects all of them (the causal mask), which is all Rust
/// implements; see todo.md.
pub const INDEXER_BUDGET: usize = 2048;

// PLE (per-layer embeddings), config names in the comments.
pub const NGRAM_SIZE: usize = 3; // ngram_size
pub const HEADS_PER_NGRAM: usize = 8; // heads_per_ngram
pub const EOS_TOKEN: i64 = 248044; // eos_token_id
pub const PLE_CONV_KERNEL: usize = 4; // ple_conv_kernel_size
/// The PLE convolution dilation is the n-gram size (`conv_dilation =
/// config.ngram_size` in Qwen4MoeTextPLELayer): taps t, t-3, t-6, t-9.
pub const PLE_CONV_DILATION: usize = NGRAM_SIZE;
pub const SPLIT_NGRAM_PARTS: usize = 128; // split_ngram_parts
pub const NGRAM_VOCAB_DIVISOR: usize = 512; // make_ngram_vocab_size_divisible_by
/// The layer (0-based) that has a PLE block. The config lists
/// `ple_layer_ids: [2]` and the reference decoder layer builds `self.ple` when
/// `layer_idx + 1 in ple_layer_ids`, so the id is 1-based and the layer is
/// index 1. PLE runs before the attention hyper connection.
pub const PLE_LAYER: usize = 1;

/// Whether layer `index` uses full attention (layer_types in the config):
/// every fourth layer (3, 7, ..., 39); all the others use linear attention.
pub fn is_full_attention(index: usize) -> bool {
    (index + 1) % FULL_ATTENTION_INTERVAL == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_types_follow_the_config_pattern() {
        for index in [0, 1, 2, 4, 5, 6, 38] {
            assert!(!is_full_attention(index), "layer {index}");
        }
        for index in [3, 7, 11, 39] {
            assert!(is_full_attention(index), "layer {index}");
        }
        let full = (0..LAYERS).filter(|&i| is_full_attention(i)).count();
        assert_eq!(full, 10);
    }
}
