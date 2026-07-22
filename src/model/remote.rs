//! Remote inference client — calls an external HTTP server for backbone
//! hidden-state extraction.
//!
//! This is used when the router backbone (Qwen3-0.6B) runs in a separate
//! process or on a GPU server and exposes its hidden states via HTTP.

use crate::error::{FuguError, Result};
use crate::model::inference::{HiddenState, InferenceEngine};
use crate::types::Message;
use ndarray::Array1;
use serde::{Deserialize, Serialize};
use tracing::debug;

/// Client that calls a remote inference server to extract hidden states.
pub struct RemoteInferenceClient {
    /// Base URL of the inference server.
    url: String,
    /// Optional bearer token for authentication.
    api_key: Option<String>,
    /// Expected hidden dimension (used for validation).
    hidden_dim: usize,
    /// HTTP client.
    client: reqwest::Client,
}

/// Request body sent to the remote inference server.
#[derive(Debug, Serialize)]
struct InferenceRequest {
    messages: Vec<Message>,
    #[serde(skip_serializing_if = "Option::is_none")]
    position: Option<isize>,
}

/// Response body from the remote inference server.
#[derive(Debug, Deserialize)]
struct InferenceResponse {
    hidden_state: Vec<f32>,
    #[serde(default)]
    position: Option<isize>,
    #[serde(default)]
    backend: Option<String>,
}

impl RemoteInferenceClient {
    /// Create a new remote inference client.
    pub fn new(url: String, api_key: Option<String>, hidden_dim: usize) -> Self {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(60))
            .build()
            .expect("failed to build reqwest client");

        Self {
            url,
            api_key,
            hidden_dim,
            client,
        }
    }

    /// URL of the inference server.
    pub fn url(&self) -> &str {
        &self.url
    }
}

#[async_trait::async_trait]
impl InferenceEngine for RemoteInferenceClient {
    async fn extract_hidden_state(&self, messages: &[Message]) -> Result<HiddenState> {
        let endpoint = format!("{}/v1/hidden_state", self.url.trim_end_matches('/'));

        let body = InferenceRequest {
            messages: messages.to_vec(),
            position: Some(-2),
        };

        debug!(url = %endpoint, "Remote inference request");

        let mut request = self.client.post(&endpoint).json(&body);
        if let Some(ref key) = self.api_key {
            request = request.bearer_auth(key);
        }

        let response = request.send().await.map_err(|e| {
            FuguError::ModelInference(format!("Remote inference request failed: {}", e))
        })?;

        let status = response.status();
        if !status.is_success() {
            let error_text = response.text().await.unwrap_or_default();
            return Err(FuguError::ModelInference(format!(
                "Remote inference returned HTTP {}: {}",
                status, error_text
            )));
        }

        let result: InferenceResponse = response.json().await.map_err(|e| {
            FuguError::ModelInference(format!("Failed to parse remote inference response: {}", e))
        })?;

        if result.hidden_state.len() != self.hidden_dim {
            return Err(FuguError::ModelInference(format!(
                "Hidden state dimension mismatch: expected {}, got {}",
                self.hidden_dim,
                result.hidden_state.len()
            )));
        }

        let vector = Array1::from_vec(result.hidden_state);
        let position = result.position.unwrap_or(-2);

        debug!(
            dim = vector.len(),
            position,
            backend = ?result.backend,
            "Remote hidden state received"
        );

        Ok(HiddenState { vector, position })
    }

    fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    fn backend_name(&self) -> &str {
        "remote-http"
    }
}
