//! Lettore minimale del formato safetensors: 8 byte con la lunghezza
//! dell'header, header JSON (nome -> dtype, shape, offset), poi i dati.

use crate::Result;
use serde_json::Value;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

/// Un tensore convertito in FP32, con la sua shape.
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// Un file safetensors aperto: l'header è in memoria, i dati restano su disco.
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

    /// L'intero tensore.
    pub fn read(&mut self, name: &str) -> Result<Tensor> {
        self.read_part(name, None)
    }

    /// Una sola riga di una matrice 2D, per esempio un embedding.
    pub fn read_row(&mut self, name: &str, row: usize) -> Result<Tensor> {
        self.read_part(name, Some(row))
    }

    fn read_part(&mut self, name: &str, row: Option<usize>) -> Result<Tensor> {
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
                return Err(format!("{name}: invalid row {i} for shape {shape:?}").into());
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
        let data = match dtype {
            // BF16 sono i 16 bit alti di un FP32: basta spostarli a sinistra.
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
