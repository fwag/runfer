//! Model-wide constants shared by several modules, from the official config
//! (data/config.json, text_config). Constants used by a single component live
//! in that component's module.

pub const WIDTH: usize = 2048; // hidden_size
pub const STREAMS: usize = 4; // hc_count
pub const RMS_NORM_EPS: f32 = 1e-6;
pub const LAYERS: usize = 40; // num_hidden_layers
pub const FULL_ATTENTION_INTERVAL: usize = 4; // full_attention_interval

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
