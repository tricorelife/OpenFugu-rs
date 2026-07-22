//! Local greedy text generation with Qwen3 and Candle.
//!
//! The generator consumes Hugging Face-style Qwen3 artifacts from a local
//! directory. It is intentionally CPU/F32: callers get a deterministic,
//! dependency-free local worker path without requiring CUDA. Each generation
//! constructs a fresh [`ModelForCausalLM`], so its KV cache is private to that
//! request while the underlying checkpoint tensors remain shallow-cloned.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::qwen3::{Config, ModelForCausalLM};
use tokenizers::Tokenizer;
use tracing::{debug, info};

use crate::error::{FuguError, Result};
use crate::types::Message;

const IM_END: &str = "<|im_end|>";

struct GeneratorState {
    var_builder: VarBuilder<'static>,
    config: Config,
    tokenizer: Tokenizer,
    device: Device,
    stop_token_ids: HashSet<u32>,
}

impl GeneratorState {
    fn generate(&self, messages: &[Message], max_new_tokens: usize) -> Result<String> {
        if max_new_tokens == 0 {
            return Ok(String::new());
        }

        let prompt = format_chatml(messages);
        let encoding = self.tokenizer.encode(prompt, false).map_err(|error| {
            FuguError::ModelInference(format!("Qwen3 tokenization failed: {error}"))
        })?;
        let prompt_ids = encoding.get_ids();
        let max_context = self.config.max_position_embeddings;
        if prompt_ids.is_empty() {
            return Err(FuguError::ModelInference(
                "Qwen3 ChatML prompt tokenized to zero tokens".to_string(),
            ));
        }
        if prompt_ids.len() >= max_context {
            return Err(FuguError::InvalidRequest(format!(
                "Qwen3 prompt has {} tokens, leaving no generation room in the {max_context}-token context",
                prompt_ids.len()
            )));
        }

        let generation_budget = max_new_tokens.min(max_context - prompt_ids.len());

        // ModelForCausalLM owns its KV cache. Creating it per request gives
        // concurrent calls independent, empty caches without serializing on a
        // global mutex. VarBuilder cloning only clones Tensor handles.
        let mut model = ModelForCausalLM::new(&self.config, self.var_builder.clone())
            .map_err(candle_setup_error)?;
        let mut generated = Vec::with_capacity(generation_budget);
        let mut offset = 0usize;

        for step in 0..generation_budget {
            let input_ids: &[u32] = if step == 0 {
                prompt_ids
            } else {
                &generated[generated.len() - 1..]
            };
            let input = Tensor::new(input_ids, &self.device)
                .and_then(|tensor| tensor.unsqueeze(0))
                .map_err(candle_inference_error)?;
            let logits = model
                .forward(&input, offset)
                .and_then(|tensor| tensor.squeeze(0))
                .and_then(|tensor| tensor.squeeze(0))
                .map_err(candle_inference_error)?;
            offset += input_ids.len();

            let next_token = logits
                .argmax(0)
                .and_then(|tensor| tensor.to_scalar::<u32>())
                .map_err(candle_inference_error)?;
            if self.stop_token_ids.contains(&next_token) {
                break;
            }
            generated.push(next_token);
        }

        debug!(
            prompt_tokens = prompt_ids.len(),
            completion_tokens = generated.len(),
            "Local Qwen3 generation completed"
        );
        self.tokenizer
            .decode(&generated, true)
            .map_err(|error| FuguError::ModelInference(format!("Qwen3 decoding failed: {error}")))
    }
}

/// A local, deterministic Qwen3 worker backed by Candle.
#[derive(Clone)]
pub struct LocalQwen3Generator {
    state: Arc<GeneratorState>,
}

impl LocalQwen3Generator {
    /// Load `config.json`, `tokenizer.json`, and `model.safetensors` from a
    /// Hugging Face-style model directory.
    ///
    /// The checkpoint is converted to F32 on CPU. `max_context` caps the
    /// model's configured context size and must leave room for at least one
    /// prompt token plus one generated token.
    pub fn load(model_dir: &Path, max_context: usize) -> Result<Self> {
        if max_context < 2 {
            return Err(FuguError::Config(
                "local Qwen3 max_context must be at least 2".to_string(),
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

        let config_bytes = std::fs::read(&config_path)?;
        let config_json: serde_json::Value = serde_json::from_slice(&config_bytes)
            .map_err(|error| FuguError::Config(format!("invalid Qwen3 config.json: {error}")))?;
        let mut config: Config = serde_json::from_value(config_json.clone())
            .map_err(|error| FuguError::Config(format!("invalid Qwen3 config.json: {error}")))?;
        config.max_position_embeddings = config.max_position_embeddings.min(max_context);

        let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|error| {
            FuguError::Config(format!(
                "failed to load Qwen3 tokenizer {}: {error}",
                tokenizer_path.display()
            ))
        })?;
        let im_end_id = tokenizer.token_to_id(IM_END).ok_or_else(|| {
            FuguError::Config(format!(
                "Qwen3 tokenizer {} does not define {IM_END}",
                tokenizer_path.display()
            ))
        })?;
        let mut stop_token_ids = HashSet::from([im_end_id]);
        collect_token_ids(config_json.get("eos_token_id"), &mut stop_token_ids);
        let generation_config_path = model_dir.join("generation_config.json");
        if generation_config_path.is_file() {
            let generation_json: serde_json::Value = serde_json::from_slice(&std::fs::read(
                &generation_config_path,
            )?)
            .map_err(|error| {
                FuguError::Config(format!("invalid Qwen3 generation_config.json: {error}"))
            })?;
            collect_token_ids(generation_json.get("eos_token_id"), &mut stop_token_ids);
        }

        let device = Device::Cpu;
        info!(path = %weights_path.display(), "Loading local Qwen3 generator");
        let loaded = candle_core::safetensors::load(&weights_path, &device).map_err(|error| {
            FuguError::Config(format!(
                "failed to load Qwen3 weights {}: {error}",
                weights_path.display()
            ))
        })?;
        let mut tensors = HashMap::with_capacity(loaded.len());
        for (name, tensor) in loaded {
            tensors.insert(
                name,
                tensor.to_dtype(DType::F32).map_err(candle_setup_error)?,
            );
        }
        let var_builder = VarBuilder::from_tensors(tensors, DType::F32, &device);

        info!(
            max_context = config.max_position_embeddings,
            stop_tokens = stop_token_ids.len(),
            "Local Qwen3 generator ready"
        );
        Ok(Self {
            state: Arc::new(GeneratorState {
                var_builder,
                config,
                tokenizer,
                device,
                stop_token_ids,
            }),
        })
    }

    /// Generate a completion with greedy argmax decoding.
    ///
    /// CPU inference runs on Tokio's blocking pool, so it does not stall the
    /// async executor. Generation stops before `<|im_end|>` or any EOS token
    /// declared by the model configuration.
    pub async fn generate(&self, messages: &[Message], max_new_tokens: usize) -> Result<String> {
        let state = Arc::clone(&self.state);
        let messages = messages.to_vec();
        tokio::task::spawn_blocking(move || state.generate(&messages, max_new_tokens))
            .await
            .map_err(|error| {
                FuguError::ModelInference(format!("local Qwen3 generation task failed: {error}"))
            })?
    }

    /// Effective context window after applying the caller's load-time cap.
    pub fn max_context(&self) -> usize {
        self.state.config.max_position_embeddings
    }
}

/// Render messages using Qwen's ChatML wire format and append the assistant
/// generation prompt. Explicit formatting avoids depending on a Jinja runtime.
pub fn format_chatml(messages: &[Message]) -> String {
    let body_capacity = messages
        .iter()
        .map(|message| message.content.len() + 40)
        .sum::<usize>();
    let mut prompt = String::with_capacity(body_capacity + 30);
    for message in messages {
        prompt.push_str("<|im_start|>");
        prompt.push_str(&message.role.to_string());
        prompt.push('\n');
        prompt.push_str(&message.content);
        prompt.push_str("<|im_end|>\n");
    }
    prompt.push_str("<|im_start|>assistant\n");
    prompt
}

fn collect_token_ids(value: Option<&serde_json::Value>, output: &mut HashSet<u32>) {
    match value {
        Some(serde_json::Value::Number(number)) => {
            if let Some(id) = number.as_u64().and_then(|id| u32::try_from(id).ok()) {
                output.insert(id);
            }
        }
        Some(serde_json::Value::Array(values)) => {
            for value in values {
                collect_token_ids(Some(value), output);
            }
        }
        _ => {}
    }
}

fn candle_setup_error(error: candle_core::Error) -> FuguError {
    FuguError::Config(format!("Candle Qwen3 generator setup failed: {error}"))
}

fn candle_inference_error(error: candle_core::Error) -> FuguError {
    FuguError::ModelInference(format!("Candle Qwen3 generation failed: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Role;

    #[test]
    fn chatml_formats_all_supported_roles_in_order() {
        let messages = vec![
            Message::system("Follow instructions."),
            Message::user("Hello"),
            Message::assistant("Hi!"),
            Message::new(Role::Tool, "tool result"),
        ];

        assert_eq!(
            format_chatml(&messages),
            concat!(
                "<|im_start|>system\nFollow instructions.<|im_end|>\n",
                "<|im_start|>user\nHello<|im_end|>\n",
                "<|im_start|>assistant\nHi!<|im_end|>\n",
                "<|im_start|>tool\ntool result<|im_end|>\n",
                "<|im_start|>assistant\n",
            )
        );
    }

    #[test]
    fn chatml_preserves_content_verbatim() {
        let messages = vec![Message::user("first line\nsecond: <xml> & symbols")];
        assert_eq!(
            format_chatml(&messages),
            concat!(
                "<|im_start|>user\n",
                "first line\nsecond: <xml> & symbols",
                "<|im_end|>\n<|im_start|>assistant\n",
            )
        );
    }

    #[test]
    fn chatml_empty_history_is_an_assistant_generation_prompt() {
        assert_eq!(format_chatml(&[]), "<|im_start|>assistant\n");
    }

    #[test]
    fn eos_token_ids_accept_scalar_and_array_forms() {
        let mut ids = HashSet::new();
        collect_token_ids(Some(&serde_json::json!(151_645)), &mut ids);
        collect_token_ids(Some(&serde_json::json!([151_643, 151_645])), &mut ids);
        assert_eq!(ids, HashSet::from([151_643, 151_645]));
    }
}
