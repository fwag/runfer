//! Da dove arrivano i pesi. Il calcolo chiede un tensore per nome e shape
//! attesa, senza sapere in quale file si trovi.

use crate::safetensors::Shard;
use crate::Result;
use std::collections::{hash_map::Entry, HashMap};
use std::path::{Path, PathBuf};

const EMBED_TOKENS: &str = "model.language_model.embed_tokens.weight";
/// Nome della riga dell'ID 7 negli estratti di data/layer0.safetensors.
const EXTRACT_TOKEN: usize = 7;
const EXTRACT_EMBEDDING: &str = "embedding_id_7";

pub enum WeightSource {
    /// Gli estratti in data/: pochi tensori e un solo embedding (ID 7).
    Extracts(Vec<Shard>),
    /// Un checkpoint completo: l'indice dice in quale shard sta ogni tensore.
    /// Gli shard si aprono la prima volta che servono.
    Checkpoint {
        dir: PathBuf,
        weight_map: HashMap<String, String>,
        shards: HashMap<String, Shard>,
    },
}

impl WeightSource {
    pub fn extracts() -> Result<Self> {
        let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
        let files = ["layer0", "qkv", "gates"]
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

    /// Il file che contiene `name`, aperto.
    fn shard_for(&mut self, name: &str) -> Result<&mut Shard> {
        match self {
            Self::Extracts(files) => files
                .iter_mut()
                .find(|f| f.contains(name))
                .ok_or_else(|| format!("{name} non è negli estratti di data/").into()),
            Self::Checkpoint {
                dir,
                weight_map,
                shards,
            } => {
                let file = weight_map
                    .get(name)
                    .ok_or_else(|| format!("{name} non è nell'indice"))?;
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

    /// Legge un tensore e controlla che abbia la shape attesa.
    pub fn tensor(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let t = self.shard_for(name)?.read(name)?;
        if t.shape != shape {
            return Err(format!("{name}: shape {:?}, attesa {shape:?}", t.shape).into());
        }
        Ok(t.data)
    }

    /// La riga della tabella degli embedding per `token`.
    pub fn embedding(&mut self, token: usize, width: usize) -> Result<Vec<f32>> {
        let t = match self {
            Self::Extracts(_) if token != EXTRACT_TOKEN => {
                return Err(format!("gli estratti contengono solo l'ID {EXTRACT_TOKEN}").into())
            }
            Self::Extracts(_) => self
                .shard_for(EXTRACT_EMBEDDING)?
                .read_row(EXTRACT_EMBEDDING, 0)?,
            Self::Checkpoint { .. } => self
                .shard_for(EMBED_TOKENS)?
                .read_row(EMBED_TOKENS, token)?,
        };
        if t.shape != [width] {
            return Err(format!("embedding: shape {:?}, attesa [{width}]", t.shape).into());
        }
        Ok(t.data)
    }
}
