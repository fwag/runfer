mod layer0;
mod ops;
mod safetensors;
mod weights;

use layer0::{normalized_heads, Layer0, Layer0State, TokenOutputs, HEAD_DIM, WIDTH};
use serde_json::{json, Map, Value};
use std::{error::Error, path::Path};
use weights::WeightSource;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

const USAGE: &str = "usage: qwen-first-gate [--tokens=A,B,C] [--qkv | --heads] [--gates] [checkpoint_dir [token_id]]
  no part flag: the hyper_mix output (`mixed`) of each token
  --qkv    query/key/value after the convolution
  --heads  query/key/value as normalized heads (not with --qkv)
  --gates  log_decay/decay/beta
  checkpoint_dir alone requires --tokens=; with token_id it runs that single token";

/// What the command line asks for.
#[derive(Debug)]
struct Options {
    tokens: Vec<usize>,
    /// True if the output is an array with one value per position.
    array: bool,
    qkv: bool,
    heads: bool,
    gates: bool,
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
            } else if !["--qkv", "--heads", "--gates"].contains(&flag.as_str()) {
                return Err(format!("unknown flag {flag}\n{USAGE}").into());
            }
        }
        let has = |name: &str| flags.iter().any(|f| f == name);
        let (qkv, heads, gates) = (has("--qkv"), has("--heads"), has("--gates"));
        if qkv && heads {
            return Err(format!("--qkv and --heads both define query/key/value\n{USAGE}").into());
        }

        let array = tokens.is_some();
        let (dir, tokens) = match (positional.as_slice(), tokens) {
            ([], tokens) => (None, tokens.unwrap_or(vec![7])),
            ([dir], Some(tokens)) => (Some(dir.clone()), tokens),
            ([_], None) => return Err(format!("a checkpoint needs --tokens=\n{USAGE}").into()),
            ([dir, id], None) => (Some(dir.clone()), vec![id.parse()?]),
            ([_, _], Some(_)) => {
                return Err(format!("--tokens= is not combined with a token_id\n{USAGE}").into())
            }
            _ => return Err(USAGE.into()),
        };
        Ok(Self {
            tokens,
            array,
            qkv,
            heads,
            gates,
            dir,
        })
    }
}

/// The JSON value of one position: `mixed` by default, otherwise an object
/// with the keys of the requested parts.
fn position_json(out: &TokenOutputs, options: &Options) -> Value {
    if !(options.qkv || options.heads || options.gates) {
        return json!(out.mixed);
    }
    let mut map = Map::new();
    if options.heads {
        let query_scale = 1.0 / (HEAD_DIM as f32).sqrt();
        map.insert(
            "query".into(),
            json!(normalized_heads(&out.query, query_scale)),
        );
        map.insert("key".into(), json!(normalized_heads(&out.key, 1.0)));
        let value: Vec<&[f32]> = out.value.chunks_exact(HEAD_DIM).collect();
        map.insert("value".into(), json!(value));
    }
    if options.qkv {
        map.insert("query".into(), json!(out.query));
        map.insert("key".into(), json!(out.key));
        map.insert("value".into(), json!(out.value));
    }
    if options.gates {
        map.insert("log_decay".into(), json!(out.gates.log_decay));
        map.insert("decay".into(), json!(out.gates.decay));
        map.insert("beta".into(), json!(out.gates.beta));
    }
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
        let out = layer.step(&x, &mut state);
        positions.push(position_json(&out, &options));
    }

    if options.array {
        println!("{}", Value::Array(positions));
    } else {
        println!("{}", positions[0]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Options> {
        Options::parse(args.iter().map(|a| a.to_string()))
    }

    #[test]
    fn parses_tokens_and_parts() {
        let o = parse(&["--heads", "--tokens=1719,12515,369", "--gates"]).unwrap();
        assert_eq!(o.tokens, [1719, 12515, 369]);
        assert!(o.array && o.heads && o.gates && !o.qkv && o.dir.is_none());
        // Legacy form: checkpoint plus a single token, printed without an array.
        let o = parse(&["--qkv", "dir", "42"]).unwrap();
        assert_eq!((o.tokens, o.array), (vec![42], false));
    }

    #[test]
    fn rejects_inconsistent_arguments() {
        assert!(parse(&["--qkv", "--heads"]).is_err());
        assert!(parse(&["dir"]).is_err());
        assert!(parse(&["--tokens=1,2", "dir", "3"]).is_err());
        assert!(parse(&["--tokens=1,x"]).is_err());
        assert!(parse(&["--two-tokens"]).is_err());
    }
}
