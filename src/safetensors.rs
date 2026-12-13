//! Minimal safetensors reader: 8 bytes with the header length, a JSON
//! header (name -> dtype, shape, offsets), then the data.

use crate::Result;
use serde_json::Value;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

/// A tensor converted to FP32, with its shape.
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// An open safetensors file: the header is in memory, the data stays on disk.
pub struct Shard {
    file: File,
    header: Value,
    data_start: u64,
}

impl Shard {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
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

    pub fn contains(&self, name: &str) -> bool {
        self.header.get(name).is_some()
    }

    /// A string from the `__metadata__` section of the header.
    pub fn metadata(&self, key: &str) -> Option<&str> {
        self.header["__metadata__"][key].as_str()
    }

    /// The whole tensor.
    pub fn read(&mut self, name: &str) -> Result<Tensor> {
        self.read_part(name, None)
    }

    /// One slice along dimension 0 of a tensor with at least 2 dimensions:
    /// a row of an embedding table, or one expert of a [experts, rows, cols]
    /// tensor. The result has the remaining dimensions as shape.
    pub fn read_slice(&mut self, name: &str, index: usize) -> Result<Tensor> {
        self.read_part(name, Some(index))
    }

    fn read_part(&mut self, name: &str, slice: Option<usize>) -> Result<Tensor> {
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
        let (offset, count) = if let Some(i) = slice {
            if shape.len() < 2 || i >= shape[0] {
                return Err(format!("{name}: invalid slice {i} for shape {shape:?}").into());
            }
            // A slice along dimension 0 is contiguous: product of the other dims.
            let len: usize = shape[1..].iter().product();
            shape.remove(0);
            (i * len * item, len * item)
        } else {
            (0, size)
        };
        self.file
            .seek(SeekFrom::Start(self.data_start + start + offset as u64))?;
        let mut bytes = vec![0; count];
        self.file.read_exact(&mut bytes)?;
        let data = match dtype {
            // BF16 is the upper 16 bits of an FP32: shifting left is enough.
            "BF16" => bytes
                .chunks_exact(2)
                .map(|p| f32::from_bits(u32::from(u16::from_le_bytes([p[0], p[1]])) << 16))
                .collect(),
            _ => bytes
                .chunks_exact(4)
                .map(|p| f32::from_le_bytes([p[0], p[1], p[2], p[3]]))
                .collect(),
        };
        Ok(Tensor { shape, data })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_slice_handles_2d_and_3d_tensors() {
        // A [2, 2, 3] F32 tensor "a" with values 0..12 and a [3, 2] BF16
        // tensor "b" (1.0, 2.0, ..., 6.0). BF16 1.0 = 0x3F80, 2.0 = 0x4000,
        // 3.0 = 0x4040, 4.0 = 0x4080, 5.0 = 0x40A0, 6.0 = 0x40C0.
        let header = r#"{"a":{"dtype":"F32","shape":[2,2,3],"data_offsets":[0,48]},
            "b":{"dtype":"BF16","shape":[3,2],"data_offsets":[48,60]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        for v in 0..12 {
            bytes.extend((v as f32).to_le_bytes());
        }
        for h in [0x3F80_u16, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0] {
            bytes.extend(h.to_le_bytes());
        }
        let path = std::env::temp_dir().join(format!("read_slice_test_{}.st", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let mut shard = Shard::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();

        // Slice 1 of "a" is the second [2, 3] block: values 6..12.
        let t = shard.read_slice("a", 1).unwrap();
        assert_eq!(t.shape, [2, 3]);
        assert_eq!(t.data, [6.0, 7.0, 8.0, 9.0, 10.0, 11.0]);
        // Row 2 of "b" is [5, 6].
        let t = shard.read_slice("b", 2).unwrap();
        assert_eq!(t.shape, [2]);
        assert_eq!(t.data, [5.0, 6.0]);
        assert!(shard.read_slice("a", 2).is_err());
    }
}
