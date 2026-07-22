//! Local Candle Qwen3 backbone for the TRINITY router.
//!
//! This is the production local-inference path. It loads Qwen3-0.6B from a
//! Hugging Face-style directory, optionally replaces the eight matrices that
//! affect routing with OpenFugu's published SVF-adapted checkpoints, tokenizes
//! the raw `role: content` transcript, and returns the penultimate-token hidden
//! state from the backbone (the LM head is never executed).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::qwen3::{Config, Model};
use tokenizers::Tokenizer;
use tracing::{debug, info};

use crate::error::{FuguError, Result};
use crate::format::format_messages_raw;
use crate::model::inference::{HiddenState, InferenceEngine};
use crate::types::Message;

/// Published checkpoint mapping.
///
/// The Nx/Bumblebee artifacts store the seven layer-26 linear kernels as
/// `[in, out]`, including the square K/V matrices, so their transpose cannot be
/// inferred from shape. The embedding is already `[vocab, hidden]`.
const ADAPTED: &[(&str, &str, usize, usize, bool)] = &[
    (
        "model.embed_tokens.weight",
        "embed.safetensors",
        151_936,
        1_024,
        false,
    ),
    (
        "model.layers.26.self_attn.q_proj.weight",
        "0002_query.kernel.safetensors",
        2_048,
        1_024,
        true,
    ),
    (
        "model.layers.26.self_attn.k_proj.weight",
        "key.safetensors",
        1_024,
        1_024,
        true,
    ),
    (
        "model.layers.26.self_attn.v_proj.weight",
        "value.safetensors",
        1_024,
        1_024,
        true,
    ),
    (
        "model.layers.26.self_attn.o_proj.weight",
        "output.safetensors",
        1_024,
        2_048,
        true,
    ),
    (
        "model.layers.26.mlp.gate_proj.weight",
        "gate.safetensors",
        3_072,
        1_024,
        true,
    ),
    (
        "model.layers.26.mlp.up_proj.weight",
        "intermediate.safetensors",
        3_072,
        1_024,
        true,
    ),
    (
        "model.layers.26.mlp.down_proj.weight",
        "ffn_output.safetensors",
        1_024,
        3_072,
        true,
    ),
];

struct CandleState {
    var_builder: VarBuilder<'static>,
    config: Config,
    tokenizer: Tokenizer,
    device: Device,
}

impl CandleState {
    fn forward_text(&self, text: &str) -> Result<HiddenState> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| FuguError::ModelInference(format!("Qwen3 tokenization failed: {e}")))?;
        let token_ids = encoding.get_ids();
        if token_ids.len() < 2 {
            return Err(FuguError::ModelInference(format!(
                "router transcript tokenized to {} token(s); at least 2 are required",
                token_ids.len()
            )));
        }
        if token_ids.len() > self.config.max_position_embeddings {
            return Err(FuguError::ModelInference(format!(
                "router transcript has {} tokens, exceeding max_sequence_length {}",
                token_ids.len(),
                self.config.max_position_embeddings
            )));
        }

        let input = Tensor::new(token_ids, &self.device)
            .and_then(|tensor| tensor.unsqueeze(0))
            .map_err(candle_inference_error)?;

        // A fresh model gives each independent routing call an empty KV cache.
        // VarBuilder tensors are shallow-cloned, so this does not reread the
        // checkpoint or duplicate the full parameter allocation.
        let mut model =
            Model::new(&self.config, self.var_builder.clone()).map_err(candle_inference_error)?;
        let hidden = model.forward(&input, 0).map_err(candle_inference_error)?;
        let sequence_len = hidden.dim(1).map_err(candle_inference_error)?;
        let vector = hidden
            .i((0, sequence_len - 2))
            .and_then(|tensor| tensor.to_dtype(DType::F32))
            .and_then(|tensor| tensor.to_vec1::<f32>())
            .map_err(candle_inference_error)?;

        if vector.len() != self.config.hidden_size {
            return Err(FuguError::ModelInference(format!(
                "Qwen3 hidden state has {} values, expected {}",
                vector.len(),
                self.config.hidden_size
            )));
        }

        debug!(
            tokens = token_ids.len(),
            hidden_dim = vector.len(),
            "Candle Qwen3 hidden state extracted"
        );
        Ok(HiddenState {
            vector: ndarray::Array1::from_vec(vector),
            position: -2,
        })
    }
}

/// Real local Qwen3 inference engine backed by Candle.
#[derive(Clone)]
pub struct CandleQwen3Engine {
    state: Arc<CandleState>,
}

impl CandleQwen3Engine {
    /// Load a Qwen3 model and, optionally, OpenFugu's published adapted
    /// matrices. CPU/F32 is intentionally used to match the reference
    /// Transformers route and to work on machines without CUDA.
    pub fn load(
        model_dir: &Path,
        adapted_weights_path: Option<&Path>,
        apply_svf: bool,
        max_sequence_length: usize,
    ) -> Result<Self> {
        if max_sequence_length < 2 {
            return Err(FuguError::Config(
                "router.max_sequence_length must be at least 2".to_string(),
            ));
        }

        let config_path = model_dir.join("config.json");
        let tokenizer_path = model_dir.join("tokenizer.json");
        let weights_path = model_dir.join("model.safetensors");
        for path in [&config_path, &tokenizer_path, &weights_path] {
            if !path.is_file() {
                return Err(FuguError::Config(format!(
                    "local Qwen3 artifact is missing: {}",
                    path.display()
                )));
            }
        }

        let mut config: Config = serde_json::from_slice(&std::fs::read(&config_path)?)
            .map_err(|e| FuguError::Config(format!("invalid Qwen3 config.json: {e}")))?;
        config.max_position_embeddings = config.max_position_embeddings.min(max_sequence_length);

        let device = Device::Cpu;
        info!(path = %weights_path.display(), "Loading local Qwen3 backbone");
        let base = candle_core::safetensors::load(&weights_path, &device)
            .map_err(|e| FuguError::Config(format!("failed to load Qwen3 weights: {e}")))?;
        let mut tensors: HashMap<String, Tensor> = HashMap::with_capacity(base.len());
        for (name, tensor) in base {
            // `Model` is backbone-only. Keeping the tied language-model head
            // would waste roughly 600 MiB after the BF16 -> F32 conversion.
            if !name.starts_with("model.") {
                continue;
            }
            tensors.insert(
                name,
                tensor.to_dtype(DType::F32).map_err(candle_config_error)?,
            );
        }

        if apply_svf {
            let adapted_dir = adapted_weights_path.ok_or_else(|| {
                FuguError::Config(
                    "router.apply_svf=true requires router.adapted_weights_path".to_string(),
                )
            })?;
            apply_adapted_matrices(&mut tensors, adapted_dir, &device)?;
            info!(path = %adapted_dir.display(), "Applied OpenFugu adapted matrices");
        }

        let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|e| {
            FuguError::Config(format!(
                "failed to load Qwen3 tokenizer {}: {e}",
                tokenizer_path.display()
            ))
        })?;
        let var_builder = VarBuilder::from_tensors(tensors, DType::F32, &device);

        info!(
            hidden_dim = config.hidden_size,
            max_sequence_length = config.max_position_embeddings,
            apply_svf,
            "Local Candle Qwen3 backend ready"
        );
        Ok(Self {
            state: Arc::new(CandleState {
                var_builder,
                config,
                tokenizer,
                device,
            }),
        })
    }

    /// Extract a hidden state from an already-formatted raw transcript.
    /// Primarily useful for numerical parity tools.
    pub async fn extract_from_text(&self, text: impl Into<String>) -> Result<HiddenState> {
        let state = Arc::clone(&self.state);
        let text = text.into();
        tokio::task::spawn_blocking(move || state.forward_text(&text))
            .await
            .map_err(|e| FuguError::ModelInference(format!("Candle inference task failed: {e}")))?
    }
}

#[async_trait::async_trait]
impl InferenceEngine for CandleQwen3Engine {
    async fn extract_hidden_state(&self, messages: &[Message]) -> Result<HiddenState> {
        self.extract_from_text(format_messages_raw(messages)).await
    }

    fn hidden_dim(&self) -> usize {
        self.state.config.hidden_size
    }

    fn backend_name(&self) -> &str {
        "candle-qwen3"
    }
}

fn apply_adapted_matrices(
    tensors: &mut HashMap<String, Tensor>,
    adapted_dir: &Path,
    device: &Device,
) -> Result<()> {
    for (model_key, filename, rows, columns, transpose) in ADAPTED {
        let path = resolve_adapted_path(adapted_dir, filename);
        let mut loaded = candle_core::safetensors::load(&path, device).map_err(|e| {
            FuguError::Config(format!(
                "failed to load adapted checkpoint {}: {e}",
                path.display()
            ))
        })?;
        if loaded.len() != 1 {
            return Err(FuguError::Config(format!(
                "adapted checkpoint {} must contain exactly one tensor, found {}",
                path.display(),
                loaded.len()
            )));
        }
        let (_, tensor) = loaded.drain().next().expect("length checked");
        let tensor = orient_adapted_tensor(
            tensor.to_dtype(DType::F32).map_err(candle_config_error)?,
            *rows,
            *columns,
            *transpose,
            &path,
        )?;

        if tensors.insert((*model_key).to_string(), tensor).is_none() {
            return Err(FuguError::Config(format!(
                "adapted target '{model_key}' is absent from the base Qwen3 checkpoint"
            )));
        }
    }
    Ok(())
}

fn orient_adapted_tensor(
    tensor: Tensor,
    rows: usize,
    columns: usize,
    transpose: bool,
    path: &Path,
) -> Result<Tensor> {
    let (file_rows, file_columns) = tensor.dims2().map_err(candle_config_error)?;
    if transpose {
        if (file_rows, file_columns) != (columns, rows) {
            return Err(FuguError::Config(format!(
                "adapted tensor {} has shape [{file_rows}, {file_columns}], expected [{columns}, {rows}] before transpose",
                path.display()
            )));
        }
        tensor
            .t()
            .and_then(|value| value.contiguous())
            .map_err(candle_config_error)
    } else {
        if (file_rows, file_columns) != (rows, columns) {
            return Err(FuguError::Config(format!(
                "adapted tensor {} has shape [{file_rows}, {file_columns}], expected [{rows}, {columns}]",
                path.display()
            )));
        }
        Ok(tensor)
    }
}

fn resolve_adapted_path(root: &Path, short_name: &str) -> PathBuf {
    let short = root.join(short_name);
    if short.is_file() {
        return short;
    }
    let official = match short_name {
        "embed.safetensors" => "0001_embedder.token_embedding.kernel.safetensors",
        "0002_query.kernel.safetensors" => {
            "0002_decoder.blocks.26.self_attention.query.kernel.safetensors"
        }
        "key.safetensors" => "0003_decoder.blocks.26.self_attention.key.kernel.safetensors",
        "value.safetensors" => "0004_decoder.blocks.26.self_attention.value.kernel.safetensors",
        "output.safetensors" => "0005_decoder.blocks.26.self_attention.output.kernel.safetensors",
        "gate.safetensors" => "0006_decoder.blocks.26.ffn.gate.kernel.safetensors",
        "intermediate.safetensors" => "0007_decoder.blocks.26.ffn.intermediate.kernel.safetensors",
        "ffn_output.safetensors" => "0008_decoder.blocks.26.ffn.output.kernel.safetensors",
        _ => short_name,
    };
    root.join(official)
}

fn candle_config_error(error: candle_core::Error) -> FuguError {
    FuguError::Config(format!("Candle model setup failed: {error}"))
}

fn candle_inference_error(error: candle_core::Error) -> FuguError {
    FuguError::ModelInference(format!("Candle Qwen3 forward failed: {error}"))
}

/// Resolve the three conventional artifact paths below an OpenFugu checkout.
/// This helper keeps CLI defaults explicit without baking a machine-specific
/// absolute path into the library.
pub fn artifact_paths(root: &Path) -> (PathBuf, PathBuf, PathBuf) {
    (
        root.join("artifacts/qwen3-0.6b"),
        root.join("artifacts/router_head.safetensors"),
        root.join("artifacts/checkpoints"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapted_mapping_has_unique_targets_and_files() {
        let mut targets = std::collections::HashSet::new();
        let mut files = std::collections::HashSet::new();
        for (target, file, _, _, _) in ADAPTED {
            assert!(targets.insert(*target));
            assert!(files.insert(*file));
        }
        assert_eq!(targets.len(), 8);
        // Every layer-26 linear is exported in Nx [in, out] layout. K/V are
        // square, so inferring this from shape would silently skip transpose.
        assert!(ADAPTED.iter().skip(1).all(|entry| entry.4));
    }

    #[test]
    fn artifact_paths_are_stable() {
        let root = Path::new("/tmp/openfugu");
        let (model, head, adapted) = artifact_paths(root);
        assert_eq!(model, root.join("artifacts/qwen3-0.6b"));
        assert_eq!(head, root.join("artifacts/router_head.safetensors"));
        assert_eq!(adapted, root.join("artifacts/checkpoints"));
    }

    #[test]
    fn square_adapted_matrix_is_explicitly_transposed() {
        let tensor = Tensor::from_vec(vec![1f32, 2., 3., 4.], (2, 2), &Device::Cpu).unwrap();
        let oriented =
            orient_adapted_tensor(tensor, 2, 2, true, Path::new("square.safetensors")).unwrap();
        assert_eq!(
            oriented.to_vec2::<f32>().unwrap(),
            vec![vec![1.0, 3.0], vec![2.0, 4.0]]
        );
    }

    #[test]
    fn resolves_official_checkpoint_names() {
        let root = Path::new("/missing/checkpoints");
        assert_eq!(
            resolve_adapted_path(root, "key.safetensors"),
            root.join("0003_decoder.blocks.26.self_attention.key.kernel.safetensors")
        );
    }
}
