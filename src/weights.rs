//! Where the weights come from. The computation asks for a tensor by name and
//! expected shape, without knowing which file holds it.

use crate::safetensors::Shard;
use crate::Result;
use std::collections::{hash_map::Entry, HashMap};
use std::path::{Path, PathBuf};

const EMBED_TOKENS: &str = "model.language_model.embed_tokens.weight";

pub enum WeightSource {
    /// The extracts in data/ and every weight file of the optional data/cache/:
    /// a few tensors, some embedding rows, some experts.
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
        // Every weight file in data/cache/ (not versioned, written by
        // tools/prepare_layer.py: layer{k}, experts_layer{k}[.TAG], ngram_layer{k}[.TAG],
        // embedding.TAG), in file name order. A new layer needs no code change, and
        // without the directory layer 0 still works. The golden_* files (oracle
        // outputs for the tests) live there too but are not weights: skipped.
        let cache = data.join("cache");
        if cache.is_dir() {
            let mut paths = Vec::new();
            for entry in
                std::fs::read_dir(&cache).map_err(|e| format!("{}: {e}", cache.display()))?
            {
                let path = entry?.path();
                let is_golden = path
                    .file_name()
                    .is_some_and(|n| n.to_string_lossy().starts_with("golden_"));
                if path.extension().is_some_and(|e| e == "safetensors") && !is_golden {
                    paths.push(path);
                }
            }
            paths.sort();
            for path in paths {
                files.push(Shard::open(&path)?);
            }
        }
        Self::from_files(files)
    }

    /// Builds the source from open files. The same tensor may be in several
    /// files only if it is partial everywhere (`rows:NAME` metadata): the
    /// extracts of a new sequence hold just the rows the older files lack.
    /// Anything else is a stray or stale file.
    fn from_files(files: Vec<Shard>) -> Result<Self> {
        // name -> is it partial in the files seen so far?
        let mut seen: HashMap<String, bool> = HashMap::new();
        for file in &files {
            for name in file.tensor_names() {
                let partial = file.metadata(&format!("rows:{name}")).is_some();
                if let Some(&before) = seen.get(name) {
                    if !(partial && before) {
                        return Err(format!("{name} is in more than one extract file").into());
                    }
                }
                seen.insert(name.to_string(), partial);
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
    /// `rows:NAME` metadata; several files may each hold part of them. Checks that the slice has the expected shape.
    pub fn slice(&mut self, name: &str, index: usize, shape: &[usize]) -> Result<Vec<f32>> {
        let t = match self {
            Self::Extracts(files) => {
                // The rows of `name` may be split across several files (the
                // base extracts, then those of other sequences): the first
                // file that lists the index serves it.
                let key = format!("rows:{name}");
                let mut available = Vec::new();
                let mut found = None;
                for (n, file) in files.iter().enumerate() {
                    let Some(text) = file.metadata(&key) else {
                        continue;
                    };
                    let ids: Vec<usize> = serde_json::from_str(text)?;
                    if found.is_none() {
                        found = ids.iter().position(|id| *id == index).map(|p| (n, p));
                    }
                    available.extend(ids);
                }
                let Some((n, position)) = found else {
                    available.sort_unstable();
                    available.dedup();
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

    /// Rows `start..start + count` of the 2-D tensor `name` with `cols` columns,
    /// as a row-major [count × cols]. For tensors too big to hold in FP32, read
    /// a chunk at a time (`lm_head`). Unlike `slice`, `start` is a row of the
    /// real tensor: a partial extract (`rows:NAME` metadata) would silently
    /// give the wrong rows, so it is refused.
    pub fn rows(
        &mut self,
        name: &str,
        start: usize,
        count: usize,
        cols: usize,
    ) -> Result<Vec<f32>> {
        if let Self::Extracts(files) = self {
            let key = format!("rows:{name}");
            if files.iter().any(|f| f.metadata(&key).is_some()) {
                return Err(
                    format!("{name} is a partial extract: it cannot be read by rows").into(),
                );
            }
        }
        let t = self.shard_for(name)?.read_rows(name, start, count)?;
        if t.shape[1] != cols {
            return Err(format!("{name}: {} columns, expected {cols}", t.shape[1]).into());
        }
        Ok(t.data)
    }

    /// The row of the embedding table for `token`.
    pub fn embedding(&mut self, token: usize, width: usize) -> Result<Vec<f32>> {
        self.slice(EMBED_TOKENS, token, &[width])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes a safetensors file under target/scratch with one F32 tensor
    /// `name` of shape [rows.len(), 2], whose row i is [id, id + 0.5] for the
    /// i-th original index in `rows`; `partial` adds the `rows:NAME` metadata.
    fn write_file(file: &str, name: &str, rows: &[usize], partial: bool) -> PathBuf {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/scratch");
        std::fs::create_dir_all(&dir).unwrap();
        let metadata = if partial {
            format!(r#","__metadata__":{{"rows:{name}":"{rows:?}"}}"#)
        } else {
            String::new()
        };
        let header = format!(
            r#"{{"{name}":{{"dtype":"F32","shape":[{},2],"data_offsets":[0,{}]}}{metadata}}}"#,
            rows.len(),
            rows.len() * 8
        );
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        for &id in rows {
            bytes.extend((id as f32).to_le_bytes());
            bytes.extend((id as f32 + 0.5).to_le_bytes());
        }
        let path = dir.join(format!("weights_test_{}_{file}.st", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn source(test: &str, files: &[(&str, &[usize], bool)]) -> Result<WeightSource> {
        let paths: Vec<PathBuf> = files
            .iter()
            .map(|(file, rows, partial)| write_file(&format!("{test}_{file}"), "t", rows, *partial))
            .collect();
        let shards = paths.iter().map(|p| Shard::open(p)).collect::<Result<_>>();
        for p in &paths {
            std::fs::remove_file(p).unwrap(); // the open files stay readable
        }
        WeightSource::from_files(shards?)
    }

    #[test]
    fn a_partial_tensor_can_be_split_across_files() {
        // Base file with rows 7 and 20; a second file with 3 and 20 (20 twice: the first wins).
        let mut src = source("split", &[("a", &[7, 20], true), ("b", &[3, 20], true)]).unwrap();
        assert_eq!(src.slice("t", 7, &[2]).unwrap(), [7.0, 7.5]);
        assert_eq!(src.slice("t", 3, &[2]).unwrap(), [3.0, 3.5]);
        assert_eq!(src.slice("t", 20, &[2]).unwrap(), [20.0, 20.5]);
        // A missing index lists the indices of every file, sorted, without repeats.
        let err = src.slice("t", 5, &[2]).unwrap_err().to_string();
        assert!(err.contains("available IDs: [3, 7, 20]"), "{err}");
        // Partial tensors cannot be read by rows, whichever file they are in.
        assert!(src
            .rows("t", 0, 1, 2)
            .unwrap_err()
            .to_string()
            .contains("partial"));
    }

    #[test]
    fn a_whole_tensor_in_two_files_is_an_error() {
        for files in [
            [("a", &[0, 1][..], false), ("b", &[0, 1][..], false)],
            [("a", &[0, 1][..], true), ("b", &[0, 1][..], false)],
            [("a", &[0, 1][..], false), ("b", &[2][..], true)],
        ] {
            let err = source("dup", &files).err().unwrap().to_string();
            assert!(err.contains("t is in more than one extract file"), "{err}");
        }
    }
}
