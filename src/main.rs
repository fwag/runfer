mod config;
mod full_attention;
mod head;
mod hyper_connection;
mod layer;
mod linear_attention;
mod model;
mod moe;
mod ops;
mod ple;
mod safetensors;
#[cfg(test)]
mod test_util;
mod vocab;
mod weights;

use config::{ATTN_HEAD_DIM, LAYERS};
use head::{top_candidates, HeadOutputs};
use layer::{AttentionOutputs, TokenOutputs};
use linear_attention::HEAD_DIM;
use serde_json::{json, Map, Value};
use std::{error::Error, path::Path};
use vocab::Vocab;
use weights::WeightSource;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

const USAGE: &str = "usage: qwen-first-gate [--tokens=A,B,C] [--layers=N] [--head] [--top=N [--all-positions]] [checkpoint_dir]
  --tokens=A,B,C  the token IDs of the sequence (default: 7)
  --layers=N      run the first N layers and print the last one (default: 1)
  --head          after the 40 layers run the model head (needs --layers=40) and print the
                  next-token logits instead of the layer
  --top=N         run the head (needs --layers=40) and print, instead of the JSON, a readable
                  table of the N most likely next tokens (1 to 248320) with logit and probability
  --all-positions with --top: print the table for every position, not only the last
  checkpoint_dir  read the weights from a full checkpoint instead of data/
  output: a JSON array with one object per position of the last layer, with the keys
  mixed, <attention keys>, inject, streams, moe_input, moe_inject, router_logits, expert_ids,
  expert_weights, expert_out, shared_expert_out, shared_gate, moe_out, layer_out.
  The attention keys of a linear attention layer are query, key, value, query_heads, key_heads,
  log_decay, decay, beta, core_attn_out, z, attn_out; those of a full attention layer (3, 7, ...)
  are q_proj_query, gate, query, key, value, query_rope, key_rope, attn_weights, core_attn_out,
  gated, attn_out.
  The PLE layer (layer 1) also has ngram_rows, ple_embedding, ple_key_proj, ple_key, ple_value,
  ple_query, ple_gate, ple_conv_input, ple_conv, ple_out, ple_streams.
  With --head the output is instead a JSON array with one object per position with the keys
  hidden, logits, top_ids, top_logits, next_token (the id with the highest logit), and stderr
  gets one line with the next token of the last position.";

/// What the command line asks for.
#[derive(Debug)]
struct Options {
    tokens: Vec<usize>,
    /// How many layers to run; the output is that of the last one.
    layers: usize,
    /// Run the model head after the last layer (only with all 40 layers).
    head: bool,
    /// Print this many candidates as text instead of the JSON (implies `head`).
    top: Option<usize>,
    /// With `top`: one table per position instead of the last one only.
    all_positions: bool,
    /// Checkpoint directory; `None` means the local extracts.
    dir: Option<String>,
}

impl Options {
    fn parse(args: impl Iterator<Item = String>) -> Result<Self> {
        // Flags may appear in any order; everything else is a positional argument.
        let (flags, positional): (Vec<String>, Vec<String>) =
            args.partition(|arg| arg.starts_with("--"));
        let mut tokens = None;
        let mut layers = 1;
        let mut head = false;
        let mut top = None;
        let mut all_positions = false;
        for flag in &flags {
            if let Some(list) = flag.strip_prefix("--tokens=") {
                let ids = list.split(',').map(|id| id.parse());
                tokens = Some(ids.collect::<std::result::Result<Vec<usize>, _>>()?);
            } else if let Some(count) = flag.strip_prefix("--layers=") {
                layers = count.parse()?;
                if layers == 0 {
                    return Err(format!("--layers must be at least 1\n{USAGE}").into());
                }
            } else if flag == "--head" {
                head = true;
            } else if let Some(count) = flag.strip_prefix("--top=") {
                let count: usize = count.parse()?;
                if !(1..=head::VOCAB).contains(&count) {
                    return Err(format!("--top must be between 1 and {}\n{USAGE}", head::VOCAB).into());
                }
                top = Some(count);
            } else if flag == "--all-positions" {
                all_positions = true;
            } else {
                return Err(format!("unknown flag {flag}\n{USAGE}").into());
            }
        }

        if top.is_some() && layers != LAYERS {
            return Err(format!(
                "--top needs --layers={LAYERS} (it runs the head on the last layer)\n{USAGE}"
            )
            .into());
        }
        if all_positions && top.is_none() {
            return Err(format!("--all-positions needs --top\n{USAGE}").into());
        }
        let head = head || top.is_some();
        if head && layers != LAYERS {
            return Err(format!(
                "--head needs --layers={LAYERS} (the head reads the last layer)\n{USAGE}"
            )
            .into());
        }

        let dir = match positional.as_slice() {
            [] => None,
            [dir] => Some(dir.clone()),
            _ => return Err(USAGE.into()),
        };
        Ok(Self {
            tokens: tokens.unwrap_or(vec![7]),
            layers,
            head,
            top,
            all_positions,
            dir,
        })
    }
}

/// The JSON object of one position. The keys are named like the tensors of
/// the oracle files `data/golden_*.safetensors`.
fn position_json(out: &TokenOutputs) -> Value {
    let mut map = Map::new();
    map.insert("mixed".into(), json!(out.mixed));
    match &out.attention {
        AttentionOutputs::Linear(a) => {
            map.insert("query".into(), json!(a.query));
            map.insert("key".into(), json!(a.key));
            map.insert("value".into(), json!(a.value));
            map.insert("query_heads".into(), json!(a.query_heads));
            map.insert("key_heads".into(), json!(a.key_heads));
            map.insert("log_decay".into(), json!(a.gates.log_decay));
            map.insert("decay".into(), json!(a.gates.decay));
            map.insert("beta".into(), json!(a.gates.beta));
            let core_attn_out: Vec<&[f32]> = a.core_attn_out.chunks_exact(HEAD_DIM).collect();
            map.insert("core_attn_out".into(), json!(core_attn_out));
            map.insert("z".into(), json!(a.z));
            map.insert("attn_out".into(), json!(a.attn_out));
        }
        AttentionOutputs::Full(a) => {
            // Per-head tensors are nested like the golden ones; core_attn_out
            // and gate stay flat ([4096]) and attn_weights has one row of
            // position + 1 probabilities per head.
            let heads = |x: &[f32]| -> Vec<Vec<f32>> {
                x.chunks_exact(ATTN_HEAD_DIM).map(<[f32]>::to_vec).collect()
            };
            map.insert("q_proj_query".into(), json!(heads(&a.q_proj_query)));
            map.insert("gate".into(), json!(a.gate));
            map.insert("query".into(), json!(heads(&a.query)));
            map.insert("key".into(), json!(heads(&a.key)));
            map.insert("value".into(), json!(heads(&a.value)));
            map.insert("query_rope".into(), json!(heads(&a.query_rope)));
            map.insert("key_rope".into(), json!(heads(&a.key_rope)));
            map.insert("attn_weights".into(), json!(a.attn_weights));
            map.insert("core_attn_out".into(), json!(a.core_attn_out));
            map.insert("gated".into(), json!(a.gated));
            map.insert("attn_out".into(), json!(a.attn_out));
        }
    }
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
    if let Some(ple) = &out.ple {
        map.insert("ngram_rows".into(), json!(ple.ngram_rows));
        map.insert("ple_embedding".into(), json!(ple.embedding));
        map.insert("ple_key_proj".into(), json!(ple.key_proj));
        map.insert("ple_key".into(), json!(ple.key));
        map.insert("ple_value".into(), json!(ple.value));
        map.insert("ple_query".into(), json!(ple.query));
        map.insert("ple_gate".into(), json!(ple.gate));
        map.insert("ple_conv_input".into(), json!(ple.conv_input));
        map.insert("ple_conv".into(), json!(ple.conv));
        map.insert("ple_out".into(), json!(ple.out));
        map.insert("ple_streams".into(), json!(ple.streams));
    }
    Value::Object(map)
}

/// The JSON object of one position of the head. The keys are named like the
/// tensors of data/golden_sky_head.safetensors, plus `next_token`.
fn head_json(out: &HeadOutputs) -> Value {
    json!({
        "hidden": out.hidden,
        "logits": out.logits,
        "top_ids": out.top_ids,
        "top_logits": out.top_logits,
        "next_token": out.next_token(),
    })
}

/// Prints the readable table of the candidates for the next token after each
/// requested position: the last one, or all of them with `--all-positions`.
/// Without the vocabulary file only the ids are shown.
fn print_top(options: &Options, heads: &[HeadOutputs], n: usize) {
    let vocab = match Vocab::load(&Vocab::default_path()) {
        Ok(vocab) => Some(vocab),
        Err(_) => {
            eprintln!(
                "vocabulary not found: run `tools/.venv/bin/python -I tools/tokens.py \"the sky is\"` to download it"
            );
            None
        }
    };
    // Text of a token, quoted with {:?} so that spaces, newlines and control characters show.
    let text = |id: usize| match &vocab {
        Some(v) if id < v.len() => format!("{:?}", v.decode(id)),
        Some(v) => v.decode(id),
        None => String::new(),
    };
    let ids: Vec<String> = options.tokens.iter().map(|id| id.to_string()).collect();
    match &vocab {
        Some(v) => println!("prompt: {:?}  (tokens {})", v.decode_all(&options.tokens), ids.join(", ")),
        None => println!("prompt: tokens {}", ids.join(", ")),
    }
    let first = if options.all_positions { 0 } else { heads.len() - 1 };
    for position in first..heads.len() {
        if options.all_positions {
            let seen = &options.tokens[..=position];
            match &vocab {
                Some(v) => println!("after {:?}:", v.decode_all(seen)),
                None => println!("after {} token(s):", seen.len()),
            }
        }
        println!("next token candidates:");
        for (rank, c) in top_candidates(&heads[position].logits, n).iter().enumerate() {
            println!(
                "{:4}. id {:6}  {:<14} logit {:.4}  p {:.2}%",
                rank + 1,
                c.id,
                text(c.id),
                c.logit,
                c.prob * 100.0
            );
        }
    }
}

fn main() -> Result<()> {
    let options = Options::parse(std::env::args().skip(1))?;
    let mut source = match &options.dir {
        None => WeightSource::extracts()?,
        Some(dir) => WeightSource::checkpoint(Path::new(dir))?,
    };
    let outputs = model::forward(&mut source, &options.tokens, options.layers)?;
    let last = outputs.last().expect("--layers is at least 1");
    let positions: Vec<Value> = if options.head {
        let streams: Vec<Vec<f32>> = last.iter().map(|out| out.layer_out.clone()).collect();
        let heads = head::run_head(&mut source, &streams)?;
        // The prediction for the token that follows the prompt is the last position's.
        let next = heads.last().expect("at least one token").next_token();
        if let Some(n) = options.top {
            print_top(&options, &heads, n);
            return Ok(());
        }
        eprintln!("next token: {next}");
        heads.iter().map(head_json).collect()
    } else {
        last.iter().map(position_json).collect()
    };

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
        assert_eq!(o.layers, 1);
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
    fn parses_layers() {
        assert_eq!(parse(&["--layers=2"]).unwrap().layers, 2);
        let o = parse(&["dir", "--layers=2", "--tokens=1,2"]).unwrap();
        assert_eq!(
            (o.layers, o.tokens, o.dir),
            (2, vec![1, 2], Some("dir".into()))
        );
        assert!(parse(&["--layers=0"]).is_err());
        assert!(!parse(&["--layers=40"]).unwrap().head);
        assert!(parse(&["--layers=x"]).is_err());
    }

    #[test]
    fn head_needs_all_the_layers() {
        assert!(parse(&["--layers=40", "--head"]).unwrap().head);
        let message = |args: &[&str]| parse(args).err().unwrap().to_string();
        assert!(message(&["--head"]).contains("--head needs --layers=40"));
        assert!(message(&["--head", "--layers=3"]).contains("--head needs --layers=40"));
    }

    #[test]
    fn parses_top_and_all_positions() {
        let message = |args: &[&str]| parse(args).err().unwrap().to_string();
        // --top implies the head.
        let o = parse(&["--layers=40", "--top=5"]).unwrap();
        assert_eq!((o.top, o.head, o.all_positions), (Some(5), true, false));
        let o = parse(&["--layers=40", "--top=248320", "--all-positions"]).unwrap();
        assert_eq!((o.top, o.all_positions), (Some(248_320), true));
        assert_eq!(parse(&["--layers=40"]).unwrap().top, None);
        assert!(message(&["--top=5"]).contains("--top needs --layers=40"));
        assert!(message(&["--top=5", "--layers=2"]).contains("--top needs --layers=40"));
        for bad in ["--top=0", "--top=248321", "--top=x", "--top="] {
            assert!(parse(&["--layers=40", bad]).is_err(), "{bad}");
        }
        assert!(message(&["--layers=40", "--all-positions"]).contains("--all-positions needs --top"));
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
