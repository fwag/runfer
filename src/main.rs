mod layer0;
mod ops;
mod safetensors;
mod weights;

use layer0::{
    delta_gates, first_gate, normalized_heads, GateWeights, HyperConnWeights, QkvWeights, HEAD_DIM,
    QK_DIM, WIDTH,
};
use ops::project;
use std::{collections::VecDeque, error::Error, path::Path};
use weights::WeightSource;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

const USAGE: &str = "usage: qwen-first-gate [--qkv | --two-tokens [--heads] | --heads | --gates] [checkpoint_dir token_id]";

fn main() -> Result<()> {
    // I flag possono comparire in qualunque ordine; il resto sono argomenti posizionali.
    let (flags, args): (Vec<String>, Vec<String>) = std::env::args()
        .skip(1)
        .partition(|arg| arg.starts_with("--"));
    let has = |name: &str| flags.iter().any(|f| f == name);
    if let Some(unknown) = flags
        .iter()
        .find(|f| !["--two-tokens", "--heads", "--qkv", "--gates"].contains(&f.as_str()))
    {
        return Err(format!("unknown flag {unknown}\n{USAGE}").into());
    }
    let (repeat, heads, gates) = (has("--two-tokens"), has("--heads"), has("--gates"));
    if gates && flags.len() > 1 {
        return Err(format!("--gates is not combined with other flags\n{USAGE}").into());
    }
    let show_qkv = heads || repeat || has("--qkv");

    // Default: estratti locali dell'ID 7. Altrimenti checkpoint completo e ID.
    let (mut source, token) = match args.as_slice() {
        [] => (WeightSource::extracts()?, 7),
        [dir, id] => (WeightSource::checkpoint(Path::new(dir))?, id.parse()?),
        _ => return Err(USAGE.into()),
    };

    let x = source.embedding(token, WIDTH)?;
    let mixed = first_gate(&x, &HyperConnWeights::load(&mut source)?);

    if gates {
        let g = delta_gates(&mixed, &GateWeights::load(&mut source)?);
        println!(
            "{}",
            serde_json::json!({"log_decay": g.log_decay, "decay": g.decay, "beta": g.beta})
        );
    } else if show_qkv {
        let qkv = QkvWeights::load(&mut source)?;
        // Per [7, 7] la proiezione grezza è la stessa nelle due posizioni.
        let raw = project(&qkv.projection, &mixed);
        let mut history = VecDeque::new();
        let mut steps = Vec::new();
        for _ in 0..if repeat { 2 } else { 1 } {
            let activated = layer0::conv_step(&raw, &qkv.conv, &mut history);
            let (query, rest) = activated.split_at(QK_DIM);
            let (key, value) = rest.split_at(QK_DIM);
            let step = if heads {
                let query_scale = 1.0 / (HEAD_DIM as f32).sqrt();
                serde_json::json!({
                    "query": normalized_heads(query, query_scale),
                    "key": normalized_heads(key, 1.0),
                    "value": value.chunks_exact(HEAD_DIM).collect::<Vec<_>>(),
                })
            } else {
                serde_json::json!({"query":query,"key":key,"value":value})
            };
            steps.push(step);
        }
        if repeat {
            println!("{}", serde_json::to_string(&steps)?);
        } else {
            println!("{}", steps[0]);
        }
    } else {
        println!("{}", serde_json::to_string(&mixed)?);
    }
    Ok(())
}
