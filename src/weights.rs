//! Where the weights come from. The computation asks for a tensor by name and
//! expected shape, without knowing which file holds it.

use crate::safetensors::Shard;
use crate::Result;
use std::collections::{hash_map::Entry, HashMap};
use std::path::{Path, PathBuf};

const EMBED_TOKENS: &str = "model.language_model.embed_tokens.weight";
/// Name of the ID 7 row in the data/layer0.safetensors extract.
const EXTRACT_TOKEN: usize = 7;
const EXTRACT_EMBEDDING: &str = "embedding_id_7";

pub enum WeightSource {
    /// The extracts in data/: a few tensors and a single embedding (ID 7).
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
        let files = ["layer0", "qkv", "gates", "sky"]
            .iter()
            .map(|name| Shard::open(&data.join(format!("{name}.safetensors"))))
            .collect::<Result<Vec<_>>>()?;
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

    /// The row of the embedding table for `token`.
    pub fn embedding(&mut self, token: usize, width: usize) -> Result<Vec<f32>> {
        let t = match self {
            Self::Extracts(_) if token == EXTRACT_TOKEN => self
                .shard_for(EXTRACT_EMBEDDING)?
                .read_row(EXTRACT_EMBEDDING, 0)?,
            Self::Extracts(files) => {
                // Other extracts list the original IDs of their rows in the metadata.
                let key = format!("rows:{EMBED_TOKENS}");
                let mut available = vec![EXTRACT_TOKEN];
                let mut found = None;
                for (n, file) in files.iter().enumerate() {
                    let Some(text) = file.metadata(&key) else {
                        continue;
                    };
                    let ids: Vec<usize> = serde_json::from_str(text)?;
                    match ids.iter().position(|id| *id == token) {
                        Some(row) => found = Some((n, row)),
                        None => available.extend(ids),
                    }
                }
                let Some((n, row)) = found else {
                    return Err(format!(
                        "token {token} is not in the extracts, available IDs: {available:?}"
                    )
                    .into());
                };
                files[n].read_row(EMBED_TOKENS, row)?
            }
            Self::Checkpoint { .. } => self
                .shard_for(EMBED_TOKENS)?
                .read_row(EMBED_TOKENS, token)?,
        };
        if t.shape != [width] {
            return Err(format!("embedding: shape {:?}, expected [{width}]", t.shape).into());
        }
        Ok(t.data)
    }
}
