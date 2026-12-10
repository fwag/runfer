use serde_json::Value;
use std::{
    error::Error,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const PREFIX: &str = "model.language_model.layers.0.attn_hyper_connection.";
const WIDTH: usize = 2048;
const STREAMS: usize = 4;
const RMS_NORM_EPS: f32 = 1e-6;
const QK_L2_EPS: f32 = 1e-6;
const HEAD_DIM: usize = 128;
const RANK: usize = 256;

struct Shard {
    file: File,
    header: Value,
    data_start: u64,
}

impl Shard {
    fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let mut bytes = [0; 8];
        file.read_exact(&mut bytes)?;
        let size = u64::from_le_bytes(bytes);
        if size > 100_000_000 || size + 8 > file.metadata()?.len() {
            return Err("invalid header length".into());
        }
        let header = serde_json::from_reader((&mut file).take(size))?;
        Ok(Self {
            file,
            header,
            data_start: size + 8,
        })
    }

    // Read one matrix row, or the whole named tensor. Dimensions stay explicit.
    fn read(&mut self, name: &str, row: Option<usize>) -> Result<(Vec<usize>, Vec<f32>)> {
        let t = self
            .header
            .get(name)
            .ok_or_else(|| format!("missing {name}"))?;
        let mut shape: Vec<usize> = serde_json::from_value(t["shape"].clone())?;
        let [start, end]: [u64; 2] = serde_json::from_value(t["data_offsets"].clone())?;
        let dtype = t["dtype"].as_str().ok_or("missing dtype")?;
        let item: usize = match dtype {
            "BF16" => 2,
            "F32" => 4,
            _ => return Err(format!("{name}: unsupported {dtype}").into()),
        };
        let size = shape
            .iter()
            .try_fold(item, |n, d| n.checked_mul(*d))
            .ok_or("tensor too large")?;
        if end.checked_sub(start) != Some(size as u64)
            || end > self.file.metadata()?.len() - self.data_start
        {
            return Err(format!("{name}: invalid offsets").into());
        }
        let (offset, count) = if let Some(i) = row {
            if shape.len() != 2 || i >= shape[0] {
                return Err("invalid row".into());
            }
            let width = shape[1];
            shape = vec![width];
            (i * width * item, width * item)
        } else {
            (0, size)
        };
        self.file
            .seek(SeekFrom::Start(self.data_start + start + offset as u64))?;
        let mut bytes = vec![0; count];
        self.file.read_exact(&mut bytes)?;
        let values = match dtype {
            "BF16" => bytes
                .chunks_exact(2)
                .map(|p| f32::from_bits(u32::from(u16::from_le_bytes([p[0], p[1]])) << 16))
                .collect(),
            _ => bytes
                .chunks_exact(4)
                .map(|p| f32::from_le_bytes([p[0], p[1], p[2], p[3]]))
                .collect(),
        };
        Ok((shape, values))
    }
}

fn project(matrix: &[f32], input: &[f32]) -> Vec<f32> {
    matrix
        .chunks_exact(input.len())
        .map(|row| row.iter().zip(input).map(|(w, x)| w * x).sum())
        .collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn first_gate(x: &[f32], norm: &[f32], down: &[f32], up: &[f32]) -> Vec<f32> {
    // At layer zero all four residual streams start from the same embedding.
    let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + RMS_NORM_EPS).sqrt();
    let mut normalized = Vec::with_capacity(norm.len());
    for weights in norm.chunks_exact(x.len()) {
        normalized.extend(x.iter().zip(weights).map(|(v, w)| (v / rms) * (1.0 + w)));
    }
    let mut low = project(down, &normalized);
    for v in &mut low {
        let z = *v / STREAMS as f32;
        *v = z * sigmoid(z);
    }
    let scores = project(up, &low);
    let mut mixed = vec![0.0; x.len()];
    for (stream, gate) in normalized
        .chunks_exact(x.len())
        .zip(scores.chunks_exact(x.len()))
    {
        for ((out, v), s) in mixed.iter_mut().zip(stream).zip(gate) {
            *out += v * sigmoid(*s);
        }
    }
    for v in &mut mixed {
        *v /= STREAMS as f32;
    }
    mixed
}

const QKV_NAME: &str = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight";
const CONV_NAME: &str = "model.language_model.layers.0.linear_attn.conv1d.weight";

use std::collections::VecDeque;

fn conv_step(raw: &[f32], weights: &[f32], history: &mut VecDeque<Vec<f32>>) -> Vec<f32> {
    assert_eq!(weights.len(), raw.len() * 4);
    let mut output = Vec::with_capacity(raw.len());
    for (channel, kernel) in weights.chunks_exact(4).enumerate() {
        let mut z = raw[channel] * kernel[3];
        for (lag, past) in history.iter().rev().enumerate() {
            z += past[channel] * kernel[2 - lag];
        }
        output.push(z * sigmoid(z));
    }
    if history.len() == 3 {
        history.pop_front();
    }
    history.push_back(raw.to_vec());
    output
}

fn normalized_heads(values: &[f32], scale: f32) -> Vec<Vec<f32>> {
    assert_eq!(values.len() % HEAD_DIM, 0);
    values
        .chunks_exact(HEAD_DIM)
        .map(|head| {
            let sum_sq = head.iter().map(|x| x * x).sum::<f32>();
            let factor = scale / (sum_sq + QK_L2_EPS).sqrt();
            head.iter().map(|x| x * factor).collect()
        })
        .collect()
}

#[test]
fn convolution_keeps_three_previous_raw_values_in_order() {
    let mut history = VecDeque::new();
    let weights = [0.1, 0.2, 0.3, 0.4];
    for (value, expected) in [(1.0, 0.4), (2.0, 1.1), (3.0, 2.0), (4.0, 3.0), (5.0, 4.0)] {
        let result = conv_step(&[value], &weights, &mut history);
        assert!((result[0] - expected * sigmoid(expected)).abs() < 1e-6);
    }
    assert_eq!(history.len(), 3);
}

fn main() -> Result<()> {
    // Default: compact extract of ID 7. Alternatively pass a checkpoint directory and token ID.
    let mut cli = std::env::args().skip(1).peekable();
    let repeat = cli.next_if(|arg| arg == "--two-tokens").is_some();
    let heads = cli.next_if(|arg| arg == "--heads").is_some();
    let show_qkv = heads || repeat || cli.next_if(|arg| arg == "--qkv").is_some();
    let args: Vec<_> = cli.collect();
    let (x, norm, down, up) = match args.as_slice() {
        [] => {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/layer0.safetensors");
            let mut s = Shard::open(&path)?;
            (
                s.read("embedding_id_7", Some(0))?,
                s.read(&format!("{PREFIX}hc_norm.weight"), None)?,
                s.read(&format!("{PREFIX}input_mix_weight_down.weight"), None)?,
                s.read(&format!("{PREFIX}input_mix_weight_up.weight"), None)?,
            )
        }
        [dir, id] => {
            let open =
                |n| Shard::open(&Path::new(dir).join(format!("model-{n:05}-of-00033.safetensors")));
            let mut s32 = open(32)?;
            (
                s32.read(
                    "model.language_model.embed_tokens.weight",
                    Some(id.parse()?),
                )?,
                open(11)?.read(&format!("{PREFIX}hc_norm.weight"), None)?,
                s32.read(&format!("{PREFIX}input_mix_weight_down.weight"), None)?,
                open(33)?.read(&format!("{PREFIX}input_mix_weight_up.weight"), None)?,
            )
        }
        _ => return Err("usage: qwen-first-gate [--qkv | --two-tokens [--heads] | --heads] [checkpoint_dir token_id]".into()),
    };
    let full = WIDTH * STREAMS;
    if x.0 != [WIDTH]
        || !(norm.0 == [full] || norm.0 == [STREAMS, WIDTH])
        || down.0 != [RANK, full]
        || up.0 != [full, RANK]
    {
        return Err(format!(
            "unexpected shapes: {:?} {:?} {:?} {:?}",
            x.0, norm.0, down.0, up.0
        )
        .into());
    }
    let output = first_gate(&x.1, &norm.1, &down.1, &up.1);
    if show_qkv {
        let (projection, conv) = match args.first() {
            Some(dir) => {
                let open = |n| {
                    Shard::open(&Path::new(dir).join(format!("model-{n:05}-of-00033.safetensors")))
                };
                (
                    open(32)?.read(QKV_NAME, None)?,
                    open(31)?.read(CONV_NAME, None)?,
                )
            }
            None => {
                let mut s = Shard::open(
                    &Path::new(env!("CARGO_MANIFEST_DIR")).join("data/qkv.safetensors"),
                )?;
                (s.read(QKV_NAME, None)?, s.read(CONV_NAME, None)?)
            }
        };
        if projection.0 != [8192, WIDTH] || conv.0 != [8192, 1, 4] {
            return Err(format!("unexpected QKV shapes: {:?}, {:?}", projection.0, conv.0).into());
        }
        let raw = project(&projection.1, &output);
        let mut history = VecDeque::new();
        let mut steps = Vec::new();
        let count = if repeat { 2 } else { 1 };
        for _ in 0..count {
            let activated = conv_step(&raw, &conv.1, &mut history);
            let (query, rest) = activated.split_at(2048);
            let (key, value) = rest.split_at(2048);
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
        println!("{}", serde_json::to_string(&output)?);
    }
    Ok(())
}
