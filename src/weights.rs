//! Where the weights come from. The computation asks for a tensor by name and
//! expected shape, without knowing which file holds it.

use crate::safetensors::Shard;
use crate::Result;
use std::collections::{hash_map::Entry, HashMap};
use std::path::{Path, PathBuf};

const EMBED_TOKENS: &str = "model.language_model.embed_tokens.weight";

pub enum WeightSource {
    /// The extracts in data/ (and the optional data/cache/): a few tensors and
    /// some embedding rows.
    Extracts(Vec<Shard>),
    /// A full checkpoint: the index says which shard holds each tensor.
    /// Shards are opened the first time they are needed.
    Checkpoint {
        dir: PathBuf,
        weight_map: HashMap<String, String>,
        shards: HashMap<String, Shard>,
    },
}

impl WeightSource {
    pub fn extracts() -> Result<Self> {
        let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
        let mut files = [
            "layer0",
            "qkv",
            "gates",
            "attn_out",
            "moe_router",
            "moe_experts",
            "embedding",
        ]
        .iter()
        .map(|name| Shard::open(&data.join(format!("{name}.safetensors"))))
        .collect::<Result<Vec<_>>>()?;
        // The layer 1 extracts are not versioned (see tools/prepare_layer.py):
        // without them layer 0 still works.
        for name in ["layer1", "ngram_layer1", "experts_layer1"] {
            let path = data.join("cache").join(format!("{name}.safetensors"));
            if path.exists() {
                files.push(Shard::open(&path)?);
            }
        }
        Ok(Self::Extracts(files))
    }

    pub fn checkpoint(dir: &Path) -> Result<Self> {
        let path = dir.join("model.safetensors.index.json");
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let index: serde_json::Value = serde_json::from_str(&text)?;
        let weight_map = serde_json::from_value(index["weight_map"].clone())?;
        Ok(Self::Checkpoint {
            dir: dir.to_path_buf(),
            weight_map,
            shards: HashMap::new(),
        })
    }

    /// The open file that contains `name`.
    fn shard_for(&mut self, name: &str) -> Result<&mut Shard> {
        match self {
            Self::Extracts(files) => files
                .iter_mut()
                .find(|f| f.contains(name))
                .ok_or_else(|| format!("{name} is not in the data/ extracts").into()),
            Self::Checkpoint {
                dir,
                weight_map,
                shards,
            } => {
                let file = weight_map
                    .get(name)
                    .ok_or_else(|| format!("{name} is not in the index"))?;
                Ok(match shards.entry(file.clone()) {
                    Entry::Occupied(e) => e.into_mut(),
                    Entry::Vacant(e) => {
                        let shard = Shard::open(&dir.join(e.key()))?;
                        e.insert(shard)
                    }
                })
            }
        }
    }

    /// Reads a tensor and checks that it has the expected shape.
    pub fn tensor(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let t = self.shard_for(name)?.read(name)?;
        if t.shape != shape {
            return Err(format!("{name}: shape {:?}, expected {shape:?}", t.shape).into());
        }
        Ok(t.data)
    }

    /// Reads an I64 tensor (hash tables of the PLE) and checks its shape.
    pub fn tensor_i64(&mut self, name: &str, shape: &[usize]) -> Result<Vec<i64>> {
        let t = self.shard_for(name)?.read_i64(name)?;
        if t.shape != shape {
            return Err(format!("{name}: shape {:?}, expected {shape:?}", t.shape).into());
        }
        Ok(t.data)
    }

    /// One slice along dimension 0 of `name` (a row of the embedding table, one
    /// expert of a 3D expert tensor), by its ORIGINAL index in the checkpoint.
    /// The extracts keep only some slices and list their original indices in the
    /// `rows:NAME` metadata. Checks that the slice has the expected shape.
    pub fn slice(&mut self, name: &str, index: usize, shape: &[usize]) -> Result<Vec<f32>> {
        let t = match self {
            Self::Extracts(files) => {
                let key = format!("rows:{name}");
                let mut available = Vec::new();
                let mut found = None;
                for (n, file) in files.iter().enumerate() {
                    let Some(text) = file.metadata(&key) else {
                        continue;
                    };
                    let ids: Vec<usize> = serde_json::from_str(text)?;
                    match ids.iter().position(|id| *id == index) {
                        Some(position) => found = Some((n, position)),
                        None => available.extend(ids),
                    }
                }
                let Some((n, position)) = found else {
                    return Err(format!(
                        "{name}: index {index} is not in the extracts, available IDs: {available:?}"
                    )
                    .into());
                };
                files[n].read_slice(name, position)?
            }
            Self::Checkpoint { .. } => self.shard_for(name)?.read_slice(name, index)?,
        };
        if t.shape != shape {
            return Err(format!("{name}[{index}]: shape {:?}, expected {shape:?}", t.shape).into());
        }
        Ok(t.data)
    }

    /// The row of the embedding table for `token`.
    pub fn embedding(&mut self, token: usize, width: usize) -> Result<Vec<f32>> {
        self.slice(EMBED_TOKENS, token, &[width])
    }
}
