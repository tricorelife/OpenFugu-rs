//! Minimal safetensors container reader (no external crate).
//!
//! File layout: `[u64 header_len little-endian][JSON header][raw tensor bytes]`.
//! The JSON header maps each tensor name to `{dtype, shape, data_offsets}`.
//!
//! Only **F32** tensors are materialised — the Fugu head / SVF weights are
//! small fp32 blobs. Non-F32 tensors and the reserved `__metadata__` key are
//! silently skipped so callers can cherry-pick the tensors they need.

use crate::error::{FuguError, Result};
use std::collections::BTreeMap;
use std::path::Path;

/// A single F32 tensor: its shape plus row-major values.
#[derive(Debug, Clone)]
pub struct F32Tensor {
    /// Dimensions as declared in the header.
    pub shape: Vec<usize>,
    /// Row-major (C order) element values.
    pub data: Vec<f32>,
}

impl F32Tensor {
    /// Number of elements in the tensor.
    pub fn numel(&self) -> usize {
        self.data.len()
    }
}

/// One tensor entry as described by the safetensors JSON header.
#[derive(Debug, serde::Deserialize)]
struct HeaderEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// Parse all F32 tensors from a safetensors byte buffer, keyed by name.
///
/// Returns a `BTreeMap` so iteration order is deterministic (ascending name),
/// which callers rely on when concatenating per-matrix tensors.
pub fn read_f32_tensors(bytes: &[u8]) -> Result<BTreeMap<String, F32Tensor>> {
    if bytes.len() < 8 {
        return Err(FuguError::Config(
            "safetensors: file smaller than 8-byte header length prefix".to_string(),
        ));
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let header_end = 8usize
        .checked_add(header_len)
        .ok_or_else(|| FuguError::Config("safetensors: header length overflow".to_string()))?;
    if bytes.len() < header_end {
        return Err(FuguError::Config(format!(
            "safetensors: truncated header (need {header_end} bytes, have {})",
            bytes.len()
        )));
    }
    let header: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(&bytes[8..header_end])?;
    let data = &bytes[header_end..];

    let mut out = BTreeMap::new();
    for (name, val) in header {
        if name == "__metadata__" {
            continue;
        }
        let entry: HeaderEntry = serde_json::from_value(val)?;
        if entry.dtype != "F32" {
            continue; // skip non-F32 tensors, not an error
        }
        let [start, end] = entry.data_offsets;
        if end < start || end > data.len() {
            return Err(FuguError::Config(format!(
                "safetensors: tensor '{name}' data_offsets [{start},{end}] out of range \
                 (data section is {} bytes)",
                data.len()
            )));
        }
        let raw = &data[start..end];
        let n: usize = entry.shape.iter().product(); // empty shape → 1 (scalar)
        if raw.len() != n * 4 {
            return Err(FuguError::Config(format!(
                "safetensors: tensor '{name}' byte length {} != {} (elems*4)",
                raw.len(),
                n * 4
            )));
        }
        let vals: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        out.insert(
            name,
            F32Tensor {
                shape: entry.shape,
                data: vals,
            },
        );
    }
    Ok(out)
}

/// Read and parse a safetensors file from disk into its F32 tensors.
pub fn read_file(path: &Path) -> Result<BTreeMap<String, F32Tensor>> {
    let bytes = std::fs::read(path)?;
    read_f32_tensors(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a single-tensor safetensors buffer.
    fn buf_one(name: &str, shape: &[usize], vals: &[f32]) -> Vec<u8> {
        let nbytes = vals.len() * 4;
        let shape_json = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let header = format!(
            "{{\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_json}],\
             \"data_offsets\":[0,{nbytes}]}}}}"
        );
        let mut b = (header.len() as u64).to_le_bytes().to_vec();
        b.extend_from_slice(header.as_bytes());
        for &v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    }

    #[test]
    fn test_read_single_f32_tensor() {
        let vals = vec![1.0f32, 2.0, 3.0, 4.0];
        let b = buf_one("t", &[2, 2], &vals);
        let m = read_f32_tensors(&b).unwrap();
        assert_eq!(m.len(), 1);
        let t = &m["t"];
        assert_eq!(t.shape, vec![2, 2]);
        assert_eq!(t.data, vals);
        assert_eq!(t.numel(), 4);
    }

    #[test]
    fn test_skips_metadata_and_non_f32() {
        // __metadata__ key + a BF16 tensor must both be skipped.
        let header = r#"{"__metadata__":{"format":"pt"},"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"BF16","shape":[2],"data_offsets":[8,12]}}"#;
        let mut b = (header.len() as u64).to_le_bytes().to_vec();
        b.extend_from_slice(header.as_bytes());
        b.extend_from_slice(&1.0f32.to_le_bytes());
        b.extend_from_slice(&2.0f32.to_le_bytes());
        b.extend_from_slice(&[0u8; 4]); // BF16 2 elems = 4 bytes
        let m = read_f32_tensors(&b).unwrap();
        assert_eq!(m.len(), 1);
        assert!(m.contains_key("w"));
        assert!(!m.contains_key("b"));
    }

    #[test]
    fn test_truncated_header_errors() {
        let mut b = 1000u64.to_le_bytes().to_vec(); // claims 1000-byte header
        b.extend_from_slice(b"{}");
        assert!(read_f32_tensors(&b).is_err());
    }

    #[test]
    fn test_too_small_errors() {
        assert!(read_f32_tensors(&[0u8; 4]).is_err());
    }
}
