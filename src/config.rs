//! Model-wide constants shared by several modules, from the official config
//! (data/config.json, text_config). Constants used by a single component live
//! in that component's module.

pub const WIDTH: usize = 2048; // hidden_size
pub const STREAMS: usize = 4; // hc_count
pub const RMS_NORM_EPS: f32 = 1e-6;
