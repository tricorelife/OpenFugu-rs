//! Inference engine abstraction for router backbone models.
//!
//! Provides a trait-based interface so the router can work with different
//! backends: local (candle/ort), remote HTTP, or mock for testing.

use crate::error::Result;
use crate::format::format_messages_raw;
use crate::types::Message;
use ndarray::Array1;

/// Hidden state vector extracted from the backbone model.
///
/// In the TRINITY architecture this is the penultimate-token hidden state
/// from the Qwen3-0.6B backbone, typically `h ∈ ℝ¹⁰²⁴`.
#[derive(Debug, Clone)]
pub struct HiddenState {
    /// The hidden-state vector.
    pub vector: Array1<f32>,
    /// Position index where the hidden state was extracted (e.g. -2).
    pub position: isize,
}

impl HiddenState {
    /// Create a new hidden state from a vector.
    pub fn new(vector: Array1<f32>) -> Self {
        Self {
            vector,
            position: -2, // default: penultimate token
        }
    }

    /// Dimension of the hidden-state vector.
    pub fn dim(&self) -> usize {
        self.vector.len()
    }
}

/// Trait for backbone model inference engines.
///
/// Implementations extract hidden states from a small LM backbone
/// (e.g. Qwen3-0.6B) given a formatted conversation.
#[async_trait::async_trait]
pub trait InferenceEngine: Send + Sync {
    /// Run a forward pass on the backbone and return the hidden state
    /// at the penultimate token position.
    async fn extract_hidden_state(&self, messages: &[Message]) -> Result<HiddenState>;

    /// Return the expected hidden dimension for this engine.
    fn hidden_dim(&self) -> usize;

    /// Human-readable name of the backend (e.g. "candle-qwen3-0.6b").
    fn backend_name(&self) -> &str;
}

/// A mock inference engine that produces deterministic, input-dependent
/// hidden states. Useful for testing without loading real model weights.
pub struct MockInferenceEngine {
    hidden_dim: usize,
}

impl MockInferenceEngine {
    pub fn new(hidden_dim: usize) -> Self {
        Self { hidden_dim }
    }
}

#[async_trait::async_trait]
impl InferenceEngine for MockInferenceEngine {
    async fn extract_hidden_state(&self, messages: &[Message]) -> Result<HiddenState> {
        // Build a deterministic, input-dependent vector
        let text = format_messages_raw(messages);

        let bytes = text.as_bytes();
        let mut state = Array1::<f32>::zeros(self.hidden_dim);

        for (i, &byte) in bytes.iter().enumerate() {
            let idx = i % self.hidden_dim;
            state[idx] += (byte as f32 - 128.0) / 128.0;
        }

        // L2-normalise
        let norm = state.iter().map(|&x| x * x).sum::<f32>().sqrt();
        if norm > 1e-8 {
            state.mapv_inplace(|x| x / norm);
        }

        Ok(HiddenState::new(state))
    }

    fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    fn backend_name(&self) -> &str {
        "mock-deterministic"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_mock_engine_deterministic() {
        let engine = MockInferenceEngine::new(128);
        let messages = vec![Message::user("hello world")];

        let h1 = engine.extract_hidden_state(&messages).await.unwrap();
        let h2 = engine.extract_hidden_state(&messages).await.unwrap();

        assert_eq!(h1.vector, h2.vector);
        assert_eq!(h1.dim(), 128);
    }

    #[tokio::test]
    async fn test_mock_engine_input_dependent() {
        let engine = MockInferenceEngine::new(128);

        let h1 = engine
            .extract_hidden_state(&[Message::user("hello")])
            .await
            .unwrap();
        let h2 = engine
            .extract_hidden_state(&[Message::user("world")])
            .await
            .unwrap();

        assert_ne!(h1.vector, h2.vector);
    }

    #[tokio::test]
    async fn test_mock_engine_normalised() {
        let engine = MockInferenceEngine::new(64);
        let h = engine
            .extract_hidden_state(&[Message::user("some text here")])
            .await
            .unwrap();

        let norm: f32 = h.vector.iter().map(|&x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "expected unit norm, got {norm}");
    }
}
