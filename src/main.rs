mod config;
mod hyper_connection;
mod layer;
mod linear_attention;
mod moe;
mod ops;
mod safetensors;
#[cfg(test)]
mod test_util;
mod weights;

use config::WIDTH;
use hyper_connection::initial_streams;
use layer::{Layer0, Layer0State, TokenOutputs};
use linear_attention::HEAD_DIM;
use serde_json::{json, Map, Value};
use std::{error::Error, path::Path};
use weights::WeightSource;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

const USAGE: &str = "usage: qwen-first-gate [--tokens=A,B,C] [checkpoint_dir]
  --tokens=A,B,C  the token IDs of the sequence (default: 7)
  checkpoint_dir  read the weights from a full checkpoint instead of data/
  output: a JSON array with one object per position, with the keys
  mixed, query, key, value, query_heads, key_heads, log_decay, decay, beta, core_attn_out,
  z, attn_out, inject, streams, moe_input, moe_inject, router_logits, expert_ids, expert_weights,
  expert_out, shared_expert_out, shared_gate, moe_out, layer_out";

/// What the command line asks for.
#[derive(Debug)]
struct Options {
    tokens: Vec<usize>,
    /// Checkpoint directory; `None` means the local extracts.
    dir: Option<String>,
}

impl Options {
    fn parse(args: impl Iterator<Item = String>) -> Result<Self> {
        // Flags may appear in any order; everything else is a positional argument.
        let (flags, positional): (Vec<String>, Vec<String>) =
            args.partition(|arg| arg.starts_with("--"));
        let mut tokens = None;
        for flag in &flags {
            if let Some(list) = flag.strip_prefix("--tokens=") {
                let ids = list.split(',').map(|id| id.parse());
                tokens = Some(ids.collect::<std::result::Result<Vec<usize>, _>>()?);
            } else {
                return Err(format!("unknown flag {flag}\n{USAGE}").into());
            }
        }

        let dir = match positional.as_slice() {
            [] => None,
            [dir] => Some(dir.clone()),
            _ => return Err(USAGE.into()),
        };
        Ok(Self {
            tokens: tokens.unwrap_or(vec![7]),
            dir,
        })
    }
}

/// The JSON object of one position. The keys are named like the tensors of
/// the oracle files `data/golden_*.safetensors`.
fn position_json(out: &TokenOutputs) -> Value {
    let mut map = Map::new();
    map.insert("mixed".into(), json!(out.mixed));
    map.insert("query".into(), json!(out.query));
    map.insert("key".into(), json!(out.key));
    map.insert("value".into(), json!(out.value));
    map.insert("query_heads".into(), json!(out.query_heads));
    map.insert("key_heads".into(), json!(out.key_heads));
    map.insert("log_decay".into(), json!(out.gates.log_decay));
    map.insert("decay".into(), json!(out.gates.decay));
    map.insert("beta".into(), json!(out.gates.beta));
    let core_attn_out: Vec<&[f32]> = out.core_attn_out.chunks_exact(HEAD_DIM).collect();
    map.insert("core_attn_out".into(), json!(core_attn_out));
    map.insert("z".into(), json!(out.z));
    map.insert("attn_out".into(), json!(out.attn_out));
    map.insert("inject".into(), json!(out.inject));
    map.insert("streams".into(), json!(out.streams));
    map.insert("moe_input".into(), json!(out.moe_input));
    map.insert("moe_inject".into(), json!(out.moe_inject));
    map.insert("router_logits".into(), json!(out.router_logits));
    map.insert("expert_ids".into(), json!(out.routing.experts));
    map.insert("expert_weights".into(), json!(out.routing.weights));
    map.insert("expert_out".into(), json!(out.expert_out));
    map.insert("shared_expert_out".into(), json!(out.shared_expert_out));
    map.insert("shared_gate".into(), json!([out.shared_gate]));
    map.insert("moe_out".into(), json!(out.moe_out));
    map.insert("layer_out".into(), json!(out.layer_out));
    Value::Object(map)
}

fn main() -> Result<()> {
    let options = Options::parse(std::env::args().skip(1))?;
    let mut source = match &options.dir {
        None => WeightSource::extracts()?,
        Some(dir) => WeightSource::checkpoint(Path::new(dir))?,
    };
    let layer = Layer0::load(&mut source)?;

    // One state per sequence: the convolution history crosses positions.
    let mut state = Layer0State::default();
    let mut positions = Vec::new();
    for &token in &options.tokens {
        let x = source.embedding(token, WIDTH)?;
        let out = layer.step(&initial_streams(&x), &mut state, &mut source)?;
        positions.push(position_json(&out));
    }

    println!("{}", Value::Array(positions));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Options> {
        Options::parse(args.iter().map(|a| a.to_string()))
    }

    #[test]
    fn parses_tokens_and_positionals() {
        let o = parse(&["--tokens=1719,12515,369"]).unwrap();
        assert_eq!(o.tokens, [1719, 12515, 369]);
        assert!(o.dir.is_none());
        // No arguments: the local extracts with the default token.
        let o = parse(&[]).unwrap();
        assert_eq!((o.tokens, o.dir), (vec![7], None));
        // A checkpoint with --tokens=, in any order.
        let o = parse(&["dir", "--tokens=1,2"]).unwrap();
        assert_eq!((o.tokens, o.dir), (vec![1, 2], Some("dir".to_string())));
        // A checkpoint alone uses the default token.
        let o = parse(&["dir"]).unwrap();
        assert_eq!((o.tokens, o.dir), (vec![7], Some("dir".to_string())));
    }

    #[test]
    fn rejects_inconsistent_arguments() {
        for old_flag in ["--qkv", "--heads", "--gates", "--two-tokens"] {
            assert!(parse(&[old_flag]).is_err(), "{old_flag}");
        }
        // The old single token_id after the directory is gone.
        assert!(parse(&["dir", "42"]).is_err());
        assert!(parse(&["--tokens=1,x"]).is_err());
        assert!(parse(&["a", "b", "c"]).is_err());
    }
}
