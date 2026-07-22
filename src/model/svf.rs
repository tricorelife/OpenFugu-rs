//! SVF (Singular Value Fine-tuning) weight management.
//!
//! SVF is a parameter-efficient technique that modifies the singular values
//! of frozen weight matrices without changing their singular vectors.
//!
//! Given a frozen weight matrix W with SVD decomposition `W = UΣVᵀ`:
//! - The SVF offsets `δ ∈ ℝ^k` are learned during training
//! - At inference time: `W' = U · diag(1 + δ) · Σ · Vᵀ`
//! - This preserves the energy of the original weight matrix while allowing
//!   task-specific adaptation with very few parameters.
//!
//! In the TRINITY Fugu architecture, SVF is applied to 9 projection matrices
//! of the Qwen3-0.6B backbone, with 1024 singular values per matrix
//! (total: 9216 trainable SVF parameters).

use crate::error::{FuguError, Result};
use crate::model::safetensors::F32Tensor;
use ndarray::{Array1, Array2};
use std::collections::BTreeMap;
use std::path::Path;
use tracing::{debug, info};

/// SVF weight offsets for a single matrix.
#[derive(Debug, Clone)]
pub struct SvfMatrixWeights {
    /// Singular value offsets, shape `(k,)` where `k` is the number of
    /// singular values to modify.
    pub offsets: Array1<f32>,
    /// Name of the target weight matrix (e.g. "model.layers.0.self_attn.q_proj.weight").
    pub target_name: String,
}

impl SvfMatrixWeights {
    /// Create zero offsets (identity transform — no modification).
    pub fn zeros(k: usize, target_name: impl Into<String>) -> Self {
        Self {
            offsets: Array1::zeros(k),
            target_name: target_name.into(),
        }
    }

    /// Create from a raw offset vector.
    pub fn from_vec(offsets: Vec<f32>, target_name: impl Into<String>) -> Self {
        Self {
            offsets: Array1::from_vec(offsets),
            target_name: target_name.into(),
        }
    }

    /// Number of singular values controlled by this SVF block.
    pub fn num_singular_values(&self) -> usize {
        self.offsets.len()
    }

    /// Compute the scaling factors: `1 + δ_i` for each singular value.
    pub fn scale_factors(&self) -> Array1<f32> {
        self.offsets.mapv(|d| 1.0 + d)
    }

    /// Apply SVF to a weight matrix given its SVD components.
    ///
    /// Given `W = U · Σ · Vᵀ`, scale the singular values and apply the
    /// reference `sum(S) / sum(S')` renormalisation before reconstruction.
    ///
    /// # Arguments
    /// - `u` — left singular vectors, shape `(m, k)`
    /// - `s` — singular values, shape `(k,)`
    /// - `vt` — right singular vectors (transposed), shape `(k, n)`
    ///
    /// # Returns
    /// Modified weight matrix of shape `(m, n)`.
    pub fn apply(&self, u: &Array2<f32>, s: &Array1<f32>, vt: &Array2<f32>) -> Result<Array2<f32>> {
        let k = s.len();
        if self.offsets.len() != k || u.ncols() != k || vt.nrows() != k {
            return Err(FuguError::ModelInference(format!(
                "SVF shape mismatch: offsets={}, U={:?}, S={}, Vt={:?}",
                self.offsets.len(),
                u.dim(),
                k,
                vt.dim()
            )));
        }
        if self
            .offsets
            .iter()
            .chain(s.iter())
            .any(|value| !value.is_finite())
        {
            return Err(FuguError::ModelInference(
                "SVF inputs contain NaN or infinity".to_string(),
            ));
        }

        // Scale singular values: s' = s * (1 + δ)
        let mut scaled_s = &self.scale_factors() * s;
        let original_sum = s.sum();
        if original_sum == 0.0 {
            return Ok(Array2::zeros((u.nrows(), vt.ncols())));
        }
        let scaled_sum = scaled_s.sum();
        let tolerance = f32::EPSILON * original_sum.abs().max(1.0) * k.max(1) as f32;
        if !scaled_sum.is_finite() || scaled_sum.abs() <= tolerance {
            return Err(FuguError::ModelInference(
                "SVF scaled singular-value sum is degenerate".to_string(),
            ));
        }
        scaled_s *= original_sum / scaled_sum;

        // Reconstruct: W' = U · diag(s') · Vᵀ
        // Efficiently: (U * s'[broadcast]) · Vᵀ
        let mut u_scaled = u.clone();
        for j in 0..k {
            let scale = scaled_s[j];
            for i in 0..u.nrows() {
                u_scaled[[i, j]] *= scale;
            }
        }

        Ok(u_scaled.dot(vt))
    }
}

/// Collection of SVF weights for all target matrices in the backbone.
#[derive(Debug, Clone)]
pub struct SvfWeights {
    /// Per-matrix SVF offsets.
    pub matrices: Vec<SvfMatrixWeights>,
    /// Total number of trainable SVF parameters.
    pub total_params: usize,
}

impl SvfWeights {
    /// Create zero-initialised SVF weights for `num_matrices` matrices,
    /// each controlling `singular_values_per_matrix` singular values.
    pub fn zeros(num_matrices: usize, singular_values_per_matrix: usize) -> Self {
        let matrices: Vec<SvfMatrixWeights> = (0..num_matrices)
            .map(|i| SvfMatrixWeights::zeros(singular_values_per_matrix, format!("svf_matrix_{i}")))
            .collect();

        let total_params = num_matrices * singular_values_per_matrix;

        info!(
            num_matrices,
            singular_values_per_matrix, total_params, "SVF weights initialised (zero offsets)"
        );

        Self {
            matrices,
            total_params,
        }
    }

    /// Load SVF weights from a flat float vector (as stored in the
    /// OpenFugu `vector.bin` format).
    ///
    /// The vector is split into `num_matrices` equal chunks, each of
    /// size `singular_values_per_matrix`.
    pub fn from_flat_vector(
        data: &[f32],
        num_matrices: usize,
        singular_values_per_matrix: usize,
    ) -> Result<Self> {
        let expected_len = num_matrices * singular_values_per_matrix;
        if data.len() != expected_len {
            return Err(FuguError::Config(format!(
                "SVF vector length mismatch: expected {} ({} matrices × {} sv), got {}",
                expected_len,
                num_matrices,
                singular_values_per_matrix,
                data.len()
            )));
        }

        let matrices: Vec<SvfMatrixWeights> = data
            .chunks(singular_values_per_matrix)
            .enumerate()
            .map(|(i, chunk)| SvfMatrixWeights::from_vec(chunk.to_vec(), format!("svf_matrix_{i}")))
            .collect();

        let total_params = data.len();

        debug!(
            total_params,
            num_matrices = matrices.len(),
            "SVF weights loaded from flat vector"
        );

        Ok(Self {
            matrices,
            total_params,
        })
    }

    /// Load SVF offsets from a `.safetensors` file.
    ///
    /// Upstream checkpoints do not fix a single tensor name for SVF, so the
    /// loader auto-detects one of two layouts and errors clearly otherwise:
    ///
    /// 1. **Flat** — a single F32 tensor (any name) with exactly
    ///    `num_matrices * singular_values_per_matrix` elements; used directly
    ///    as the flat offset vector.
    /// 2. **Per-matrix** — exactly `num_matrices` F32 tensors, each of length
    ///    `singular_values_per_matrix`; concatenated in ascending name order.
    ///
    /// > Note: the layout is detected by shape/count, not by name. Confirm the
    /// > tensor naming against a real checkpoint before trusting per-matrix
    /// > ordering in production.
    pub fn from_safetensors(
        path: &Path,
        num_matrices: usize,
        singular_values_per_matrix: usize,
    ) -> Result<Self> {
        let tensors = crate::model::safetensors::read_file(path)?;
        Self::from_tensor_map(tensors, num_matrices, singular_values_per_matrix)
    }

    /// Assemble SVF weights from an already-parsed safetensors tensor map.
    ///
    /// Split out from [`Self::from_safetensors`] so the layout logic is unit
    /// testable without touching disk.
    fn from_tensor_map(
        tensors: BTreeMap<String, F32Tensor>,
        num_matrices: usize,
        singular_values_per_matrix: usize,
    ) -> Result<Self> {
        let expected = num_matrices * singular_values_per_matrix;

        // Layout 1: a single tensor holding all offsets.
        if tensors.len() == 1 {
            let t = tensors.values().next().unwrap();
            if t.numel() == expected {
                return Self::from_flat_vector(&t.data, num_matrices, singular_values_per_matrix);
            }
        }

        // Layout 2: one tensor per matrix, each of length k.
        if tensors.len() == num_matrices
            && num_matrices > 0
            && tensors
                .values()
                .all(|t| t.numel() == singular_values_per_matrix)
        {
            let mut flat = Vec::with_capacity(expected);
            for t in tensors.values() {
                // BTreeMap iterates ascending by name
                flat.extend_from_slice(&t.data);
            }
            return Self::from_flat_vector(&flat, num_matrices, singular_values_per_matrix);
        }

        // Neither layout matched — report exactly what was found.
        let found: Vec<String> = tensors
            .iter()
            .map(|(n, t)| format!("{n}{:?}", t.shape))
            .collect();
        Err(FuguError::Config(format!(
            "SVF safetensors: no matching layout (expected either 1 tensor of {expected} elems, \
             or {num_matrices} tensors of {singular_values_per_matrix} elems); \
             found {} F32 tensor(s): [{}]",
            found.len(),
            found.join(", ")
        )))
    }

    /// Total number of trainable parameters across all matrices.
    pub fn total_params(&self) -> usize {
        self.total_params
    }

    /// Number of matrices.
    pub fn num_matrices(&self) -> usize {
        self.matrices.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_svf_zeros_identity() {
        let svf = SvfMatrixWeights::zeros(4, "test");
        let scales = svf.scale_factors();
        for &s in scales.iter() {
            assert!((s - 1.0).abs() < 1e-7, "zero offset should give scale=1");
        }
    }

    #[test]
    fn test_svf_apply_identity() {
        // With zero offsets, SVF should return the original matrix
        let svf = SvfMatrixWeights::zeros(2, "test");

        let u = Array2::from_shape_vec((2, 2), vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        let s = Array1::from_vec(vec![2.0, 1.0]);
        let vt = Array2::from_shape_vec((2, 2), vec![1.0, 0.0, 0.0, 1.0]).unwrap();

        let result = svf.apply(&u, &s, &vt).unwrap();

        // Should equal the original: U * diag(s) * Vt = diag(2, 1)
        assert!((result[[0, 0]] - 2.0).abs() < 1e-6);
        assert!((result[[1, 1]] - 1.0).abs() < 1e-6);
        assert!(result[[0, 1]].abs() < 1e-6);
        assert!(result[[1, 0]].abs() < 1e-6);
    }

    #[test]
    fn test_svf_apply_preserves_singular_value_sum() {
        let svf = SvfMatrixWeights::from_vec(vec![1.0, 0.0], "test");
        let u = Array2::eye(2);
        let s = Array1::from_vec(vec![2.0, 1.0]);
        let vt = Array2::eye(2);
        let result = svf.apply(&u, &s, &vt).unwrap();
        assert!((result[[0, 0]] + result[[1, 1]] - s.sum()).abs() < 1e-6);
    }

    #[test]
    fn test_svf_apply_rejects_degenerate_scaled_sum() {
        let svf = SvfMatrixWeights::from_vec(vec![-1.0, -1.0], "test");
        let u = Array2::eye(2);
        let s = Array1::from_vec(vec![2.0, 1.0]);
        let vt = Array2::eye(2);
        assert!(svf.apply(&u, &s, &vt).is_err());
    }

    #[test]
    fn test_svf_weights_zeros() {
        let svf = SvfWeights::zeros(9, 1024);
        assert_eq!(svf.num_matrices(), 9);
        assert_eq!(svf.total_params(), 9216);
    }

    #[test]
    fn test_svf_from_flat_vector() {
        let data: Vec<f32> = (0..12).map(|i| i as f32 * 0.01).collect();
        let svf = SvfWeights::from_flat_vector(&data, 3, 4).unwrap();

        assert_eq!(svf.num_matrices(), 3);
        assert_eq!(svf.total_params(), 12);
        assert_eq!(svf.matrices[0].num_singular_values(), 4);
    }

    #[test]
    fn test_svf_from_flat_vector_wrong_length() {
        let data = vec![0.0f32; 10];
        let result = SvfWeights::from_flat_vector(&data, 3, 4);
        assert!(result.is_err());
    }

    // -- safetensors layout loading ----------------------------------------

    fn tensor(shape: Vec<usize>, data: Vec<f32>) -> F32Tensor {
        F32Tensor { shape, data }
    }

    #[test]
    fn test_svf_from_tensor_map_flat() {
        // Single tensor holding all 3*4 = 12 offsets.
        let mut m = BTreeMap::new();
        m.insert(
            "router.svf".to_string(),
            tensor(vec![3, 4], (0..12).map(|i| i as f32).collect()),
        );
        let svf = SvfWeights::from_tensor_map(m, 3, 4).unwrap();
        assert_eq!(svf.num_matrices(), 3);
        assert_eq!(svf.total_params(), 12);
        assert_eq!(svf.matrices[2].offsets[3], 11.0); // last element
    }

    #[test]
    fn test_svf_from_tensor_map_per_matrix() {
        // One tensor per matrix; ascending name order svf.0, svf.1, svf.2.
        let mut m = BTreeMap::new();
        m.insert(
            "svf.0".to_string(),
            tensor(vec![4], vec![0.0, 1.0, 2.0, 3.0]),
        );
        m.insert(
            "svf.1".to_string(),
            tensor(vec![4], vec![4.0, 5.0, 6.0, 7.0]),
        );
        m.insert(
            "svf.2".to_string(),
            tensor(vec![4], vec![8.0, 9.0, 10.0, 11.0]),
        );
        let svf = SvfWeights::from_tensor_map(m, 3, 4).unwrap();
        assert_eq!(svf.total_params(), 12);
        assert_eq!(svf.matrices[0].offsets[0], 0.0);
        assert_eq!(svf.matrices[1].offsets[0], 4.0); // concatenated in name order
        assert_eq!(svf.matrices[2].offsets[3], 11.0);
    }

    #[test]
    fn test_svf_from_tensor_map_mismatch_errors() {
        let mut m = BTreeMap::new();
        m.insert("weird".to_string(), tensor(vec![7], vec![0.0; 7]));
        let err = SvfWeights::from_tensor_map(m, 3, 4).unwrap_err();
        assert!(err.to_string().contains("no matching layout"), "got: {err}");
    }

    #[test]
    fn test_svf_from_safetensors_file_roundtrip() {
        // Exercise the real on-disk path via the shared reader.
        use std::io::Write;
        let vals: Vec<f32> = (0..12).map(|i| (i as f32) * 0.1).collect();
        let nbytes = vals.len() * 4;
        let header = format!(
            "{{\"router.svf\":{{\"dtype\":\"F32\",\"shape\":[3,4],\"data_offsets\":[0,{nbytes}]}}}}"
        );
        let mut buf = (header.len() as u64).to_le_bytes().to_vec();
        buf.extend_from_slice(header.as_bytes());
        for &v in &vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let path = std::env::temp_dir().join("fugufork_svf_roundtrip.safetensors");
        std::fs::File::create(&path)
            .unwrap()
            .write_all(&buf)
            .unwrap();

        let svf = SvfWeights::from_safetensors(&path, 3, 4).unwrap();
        assert_eq!(svf.total_params(), 12);
        assert!((svf.matrices[1].offsets[1] - 0.5).abs() < 1e-6); // idx5 = 5*0.1
    }
}
