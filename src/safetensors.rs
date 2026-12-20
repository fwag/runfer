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

/// An I64 tensor (the hash tables of the PLE), with its shape.
pub struct IntTensor {
    pub shape: Vec<usize>,
    pub data: Vec<i64>,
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

    /// The names of all tensors in the file.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        let entries = self.header.as_object().into_iter().flatten();
        entries
            .map(|(name, _)| name.as_str())
            .filter(|n| *n != "__metadata__")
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

    /// `count` consecutive rows of a 2-D tensor, starting at row `start`:
    /// shape [count, cols]. Like `read_slice`, but for a range: the rows are
    /// contiguous, so it is one read of count × cols elements. This is how the
    /// 1 GB `lm_head` is consumed a chunk at a time instead of all at once.
    pub fn read_rows(&mut self, name: &str, start: usize, count: usize) -> Result<Tensor> {
        let entry = self.entry(name)?;
        if entry.dtype == "I64" {
            return Err(
                format!("{name}: I64 tensors are read with read_i64, not as floats").into(),
            );
        }
        let &[rows, cols] = entry.shape.as_slice() else {
            return Err(format!("{name}: shape {:?} is not 2-D", entry.shape).into());
        };
        if start.checked_add(count).is_none_or(|end| end > rows) {
            return Err(format!("{name}: rows {start}+{count} out of {rows}").into());
        }
        let row_bytes = cols * entry.item;
        let bytes = self.read_bytes(name, &entry, start * row_bytes, count * row_bytes)?;
        Ok(Tensor {
            shape: vec![count, cols],
            data: to_f32(&entry.dtype, &bytes),
        })
    }

    /// A whole I64 tensor. Float reads (`read`, `read_slice`) refuse I64 and
    /// this refuses every other dtype: the integers are never converted to f32,
    /// which would lose the exactness above 2^24.
    pub fn read_i64(&mut self, name: &str) -> Result<IntTensor> {
        let entry = self.entry(name)?;
        if entry.dtype != "I64" {
            return Err(format!("{name}: dtype {} is not I64", entry.dtype).into());
        }
        let bytes = self.read_bytes(name, &entry, 0, entry.size)?;
        let data = bytes
            .chunks_exact(8)
            .map(|p| i64::from_le_bytes(p.try_into().unwrap()))
            .collect();
        Ok(IntTensor {
            shape: entry.shape,
            data,
        })
    }

    /// Shape, dtype and byte range of a tensor, checked against the file size.
    fn entry(&mut self, name: &str) -> Result<Entry> {
        let t = self
            .header
            .get(name)
            .ok_or_else(|| format!("missing {name}"))?;
        let shape: Vec<usize> = serde_json::from_value(t["shape"].clone())?;
        let [start, end]: [u64; 2] = serde_json::from_value(t["data_offsets"].clone())?;
        let dtype = t["dtype"].as_str().ok_or("missing dtype")?.to_string();
        let item: usize = match dtype.as_str() {
            "BF16" => 2,
            "F32" => 4,
            "I64" => 8,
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
        Ok(Entry {
            shape,
            dtype,
            item,
            start,
            size,
        })
    }

    /// `count` bytes of a tensor starting `offset` bytes after its beginning.
    fn read_bytes(
        &mut self,
        name: &str,
        entry: &Entry,
        offset: usize,
        count: usize,
    ) -> Result<Vec<u8>> {
        debug_assert!(offset + count <= entry.size, "{name}");
        self.file.seek(SeekFrom::Start(
            self.data_start + entry.start + offset as u64,
        ))?;
        let mut bytes = vec![0; count];
        self.file.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn read_part(&mut self, name: &str, slice: Option<usize>) -> Result<Tensor> {
        let entry = self.entry(name)?;
        if entry.dtype == "I64" {
            return Err(
                format!("{name}: I64 tensors are read with read_i64, not as floats").into(),
            );
        }
        let mut shape = entry.shape.clone();
        let (offset, count) = if let Some(i) = slice {
            if shape.len() < 2 || i >= shape[0] {
                return Err(format!("{name}: invalid slice {i} for shape {shape:?}").into());
            }
            // A slice along dimension 0 is contiguous: product of the other dims.
            let len: usize = shape[1..].iter().product();
            shape.remove(0);
            (i * len * entry.item, len * entry.item)
        } else {
            (0, entry.size)
        };
        let bytes = self.read_bytes(name, &entry, offset, count)?;
        let data = to_f32(&entry.dtype, &bytes);
        Ok(Tensor { shape, data })
    }
}

/// Converts the bytes of a BF16 or F32 tensor to FP32.
fn to_f32(dtype: &str, bytes: &[u8]) -> Vec<f32> {
    match dtype {
        // BF16 is the upper 16 bits of an FP32: shifting left is enough.
        "BF16" => bytes
            .chunks_exact(2)
            .map(|p| f32::from_bits(u32::from(u16::from_le_bytes([p[0], p[1]])) << 16))
            .collect(),
        _ => bytes
            .chunks_exact(4)
            .map(|p| f32::from_le_bytes([p[0], p[1], p[2], p[3]]))
            .collect(),
    }
}

/// Header entry of one tensor.
struct Entry {
    shape: Vec<usize>,
    dtype: String,
    item: usize, // bytes per element
    start: u64,  // offset in the data section
    size: usize, // bytes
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

        // Rows 1..3 of "b" (BF16 [3, 2]) are [3, 4, 5, 6].
        let t = shard.read_rows("b", 1, 2).unwrap();
        assert_eq!(t.shape, [2, 2]);
        assert_eq!(t.data, [3.0, 4.0, 5.0, 6.0]);
        // All the rows, no rows, past the end, and a tensor that is not 2-D.
        assert_eq!(shard.read_rows("b", 0, 3).unwrap().data.len(), 6);
        assert_eq!(shard.read_rows("b", 3, 0).unwrap().data.len(), 0);
        assert!(shard.read_rows("b", 2, 2).is_err());
        assert!(shard.read_rows("a", 0, 1).is_err());
    }

    #[test]
    fn read_i64_is_exact_and_float_reads_refuse_it() {
        // "i": I64 [2, 2] = [1, -1, 2^40 + 1, i64::MAX]; "f": F32 [1] = 1.5.
        // 2^40 + 1 and i64::MAX are not representable in f32, so a conversion
        // through float would change them.
        let header = r#"{"i":{"dtype":"I64","shape":[2,2],"data_offsets":[0,32]},
            "f":{"dtype":"F32","shape":[1],"data_offsets":[32,36]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        for v in [1_i64, -1, (1 << 40) + 1, i64::MAX] {
            bytes.extend(v.to_le_bytes());
        }
        bytes.extend(1.5_f32.to_le_bytes());
        let path = std::env::temp_dir().join(format!("read_i64_test_{}.st", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let mut shard = Shard::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();

        let t = shard.read_i64("i").unwrap();
        assert_eq!(t.shape, [2, 2]);
        assert_eq!(t.data, [1, -1, (1 << 40) + 1, i64::MAX]);
        // Each direction refuses the other dtype with a clear message.
        let message = |r: Result<Tensor>| r.err().unwrap().to_string();
        assert!(message(shard.read("i")).contains("read_i64"));
        assert!(message(shard.read_slice("i", 0)).contains("read_i64"));
        let err = shard.read_i64("f").err().unwrap().to_string();
        assert!(err.contains("not I64"), "{err}");
    }
}
