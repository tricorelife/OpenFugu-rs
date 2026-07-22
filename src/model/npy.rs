//! Minimal NumPy `.npy` reader for OpenFugu vectors.
//!
//! OpenFugu publishes router vectors and trained head-only checkpoints as
//! one-dimensional NumPy arrays. Pulling in Python just to read those files
//! makes a Rust deployment unnecessarily fragile, so this module implements
//! the small subset of NPY required by the project: v1/v2/v3, little-endian
//! `f32`/`f64`, C-order, one-dimensional arrays.

use std::path::Path;

use crate::error::{FuguError, Result};

/// Read a one-dimensional floating-point `.npy` file and convert it to `f32`.
pub fn read_f32(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    parse_f32(&bytes).map_err(|error| {
        FuguError::Config(format!("invalid NumPy vector {}: {error}", path.display()))
    })
}

/// Write a one-dimensional little-endian F32 NPY v1 file.
pub fn write_f32(path: &Path, values: &[f32]) -> Result<()> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(FuguError::Config(
            "refusing to write a NumPy vector containing NaN or infinity".to_string(),
        ));
    }
    std::fs::write(path, encode_f32(values))?;
    Ok(())
}

/// Encode a one-dimensional F32 vector as NPY v1.
pub fn encode_f32(values: &[f32]) -> Vec<u8> {
    let mut header = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({},), }}",
        values.len()
    );
    let padding = (16 - ((10 + header.len() + 1) % 16)) % 16;
    header.push_str(&" ".repeat(padding));
    header.push('\n');

    let mut output = b"\x93NUMPY\x01\x00".to_vec();
    output.extend_from_slice(&(header.len() as u16).to_le_bytes());
    output.extend_from_slice(header.as_bytes());
    for value in values {
        output.extend_from_slice(&value.to_le_bytes());
    }
    output
}

/// Parse a one-dimensional little-endian `f32`/`f64` NPY payload.
pub fn parse_f32(bytes: &[u8]) -> std::result::Result<Vec<f32>, String> {
    const MAGIC: &[u8] = b"\x93NUMPY";
    if bytes.len() < 10 || &bytes[..MAGIC.len()] != MAGIC {
        return Err("missing NPY magic header".to_string());
    }

    let major = bytes[6];
    let (header_len, header_start) = match major {
        1 => {
            let raw: [u8; 2] = bytes
                .get(8..10)
                .ok_or("truncated NPY v1 header length")?
                .try_into()
                .map_err(|_| "truncated NPY v1 header length")?;
            (u16::from_le_bytes(raw) as usize, 10usize)
        }
        2 | 3 => {
            let raw: [u8; 4] = bytes
                .get(8..12)
                .ok_or("truncated NPY v2/v3 header length")?
                .try_into()
                .map_err(|_| "truncated NPY v2/v3 header length")?;
            (u32::from_le_bytes(raw) as usize, 12usize)
        }
        other => return Err(format!("unsupported NPY version {other}.{}", bytes[7])),
    };

    let header_end = header_start
        .checked_add(header_len)
        .ok_or("NPY header length overflow")?;
    let header_bytes = bytes
        .get(header_start..header_end)
        .ok_or("truncated NPY header")?;
    let header = std::str::from_utf8(header_bytes)
        .map_err(|error| format!("NPY header is not UTF-8/ASCII: {error}"))?;

    let descr = quoted_field(header, "descr")?;
    let element_size = match descr.as_str() {
        "<f4" | "=f4" | "|f4" => 4usize,
        "<f8" | "=f8" | "|f8" => 8usize,
        value if value.starts_with('>') => {
            return Err(format!("big-endian dtype '{value}' is unsupported"))
        }
        value => return Err(format!("dtype '{value}' is unsupported (expected f32/f64)")),
    };

    let fortran = bare_field(header, "fortran_order")?;
    if !fortran.starts_with("False") {
        return Err("Fortran-order arrays are unsupported".to_string());
    }

    let shape = shape_field(header)?;
    if shape.len() != 1 {
        return Err(format!(
            "expected a one-dimensional vector, found shape {:?}",
            shape
        ));
    }
    let count = shape[0];
    let data_len = count
        .checked_mul(element_size)
        .ok_or("NPY data length overflow")?;
    let data_end = header_end
        .checked_add(data_len)
        .ok_or("NPY data offset overflow")?;
    if data_end != bytes.len() {
        return Err(format!(
            "NPY payload has {} bytes, expected {data_len}",
            bytes.len().saturating_sub(header_end)
        ));
    }

    let data = &bytes[header_end..data_end];
    let values = if element_size == 4 {
        data.chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("exact chunk")))
            .collect()
    } else {
        data.chunks_exact(8)
            .map(|chunk| f64::from_le_bytes(chunk.try_into().expect("exact chunk")) as f32)
            .collect()
    };
    Ok(values)
}

fn key_position(header: &str, key: &str) -> std::result::Result<usize, String> {
    let single = format!("'{key}'");
    let double = format!("\"{key}\"");
    header
        .find(&single)
        .or_else(|| header.find(&double))
        .ok_or_else(|| format!("NPY header is missing '{key}'"))
}

fn value_start(header: &str, key: &str) -> std::result::Result<usize, String> {
    let key_pos = key_position(header, key)?;
    let colon = header[key_pos..]
        .find(':')
        .map(|offset| key_pos + offset)
        .ok_or_else(|| format!("NPY header field '{key}' has no ':'"))?;
    Ok(colon + 1 + header[colon + 1..].len() - header[colon + 1..].trim_start().len())
}

fn quoted_field(header: &str, key: &str) -> std::result::Result<String, String> {
    let start = value_start(header, key)?;
    let quote = *header
        .as_bytes()
        .get(start)
        .ok_or_else(|| format!("NPY header field '{key}' is empty"))?;
    if quote != b'\'' && quote != b'"' {
        return Err(format!("NPY header field '{key}' is not quoted"));
    }
    let rest = &header[start + 1..];
    let end = rest
        .as_bytes()
        .iter()
        .position(|byte| *byte == quote)
        .ok_or_else(|| format!("NPY header field '{key}' has no closing quote"))?;
    Ok(rest[..end].to_string())
}

fn bare_field<'a>(header: &'a str, key: &str) -> std::result::Result<&'a str, String> {
    let start = value_start(header, key)?;
    Ok(&header[start..])
}

fn shape_field(header: &str) -> std::result::Result<Vec<usize>, String> {
    let start = value_start(header, "shape")?;
    let open = header[start..]
        .find('(')
        .map(|offset| start + offset)
        .ok_or("NPY shape is not a tuple")?;
    let close = header[open + 1..]
        .find(')')
        .map(|offset| open + 1 + offset)
        .ok_or("NPY shape tuple is unterminated")?;
    let mut dims = Vec::new();
    for value in header[open + 1..close]
        .split(',')
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        dims.push(
            value
                .parse::<usize>()
                .map_err(|error| format!("invalid NPY shape dimension '{value}': {error}"))?,
        );
    }
    if dims.is_empty() {
        return Err("scalar NPY arrays are unsupported".to_string());
    }
    Ok(dims)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn npy_v1(descr: &str, shape: &str, values: &[u8]) -> Vec<u8> {
        let mut header =
            format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': ({shape}), }}");
        let padding = (16 - ((10 + header.len() + 1) % 16)) % 16;
        header.push_str(&" ".repeat(padding));
        header.push('\n');
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend_from_slice(&(header.len() as u16).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(values);
        out
    }

    #[test]
    fn parses_f32_vector() {
        let raw: Vec<u8> = [1.25f32, -2.5, 9.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let values = parse_f32(&npy_v1("<f4", "3,", &raw)).unwrap();
        assert_eq!(values, vec![1.25, -2.5, 9.0]);
    }

    #[test]
    fn parses_f64_vector_as_f32() {
        let raw: Vec<u8> = [1.5f64, -7.25]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect();
        let values = parse_f32(&npy_v1("<f8", "2,", &raw)).unwrap();
        assert_eq!(values, vec![1.5, -7.25]);
    }

    #[test]
    fn rejects_multidimensional_arrays() {
        let raw = vec![0u8; 16];
        let error = parse_f32(&npy_v1("<f4", "2, 2", &raw)).unwrap_err();
        assert!(error.contains("one-dimensional"));
    }

    #[test]
    fn rejects_truncated_payload() {
        let error = parse_f32(&npy_v1("<f4", "2,", &[0; 4])).unwrap_err();
        assert!(error.contains("payload"));
    }

    #[test]
    fn encoded_f32_roundtrips() {
        let expected = vec![0.25, -4.0, 17.5];
        assert_eq!(parse_f32(&encode_f32(&expected)).unwrap(), expected);
    }
}
