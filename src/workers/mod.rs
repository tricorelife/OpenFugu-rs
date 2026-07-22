//! Worker pool — manages connections to external LLM APIs.
//!
//! Each worker wraps an OpenAI-compatible `/v1/chat/completions` endpoint.
//! The pool is constructed from [`WorkersConfig`] or, for tests, from a
//! simple list of [`WorkerId`]s.

use crate::config::WorkersConfig;
use crate::model::LocalQwen3Generator;
use crate::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::Semaphore;

// ─── WorkerInfo ──────────────────────────────────────────────────────────────

/// Metadata and connection details for a single external worker.
#[derive(Debug, Clone)]
pub struct WorkerInfo {
    /// Unique identifier for this worker.
    pub id: WorkerId,
    /// Base URL of the OpenAI-compatible API (e.g. `https://api.openai.com`).
    pub api_url: String,
    /// Optional bearer-token for authentication.
    pub api_key: Option<String>,
    /// Model name to pass in the `model` field of the request body.
    pub model_name: String,
    provider: String,
    /// Whether the worker is considered healthy and eligible for requests.
    pub is_healthy: bool,
    options: HashMap<String, serde_json::Value>,
    backend: WorkerBackend,
    limiter: Arc<Semaphore>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorkerBackend {
    Http,
    Mock,
    LocalQwen3,
}

// ─── WorkerPool ──────────────────────────────────────────────────────────────

/// A pool of external LLM workers that the router can dispatch to.
#[derive(Clone)]
pub struct WorkerPool {
    workers: HashMap<WorkerId, WorkerInfo>,
    ordered_ids: Vec<WorkerId>,
    client: reqwest::Client,
    local_qwen3: HashMap<WorkerId, Arc<LocalQwen3Generator>>,
}

impl WorkerPool {
    // ── constructors ─────────────────────────────────────────────────────

    /// Build a pool from application configuration.
    ///
    /// Each [`WorkerConfig`] entry in `config.pool` becomes one worker.
    /// If a worker omits `api_url`, a sensible default is chosen based on
    /// the `provider` field.
    pub fn new(config: &WorkersConfig) -> Result<Self> {
        if config.max_concurrent == 0 {
            return Err(FuguError::Config(
                "workers.max_concurrent must be greater than zero".to_string(),
            ));
        }
        let mut workers = HashMap::new();
        let mut ordered_ids = Vec::with_capacity(config.pool.len());

        for wc in &config.pool {
            let id = WorkerId(wc.id.clone());
            if id.0.trim().is_empty() {
                return Err(FuguError::Config(
                    "worker IDs must not be empty".to_string(),
                ));
            }
            if workers.contains_key(&id) {
                return Err(FuguError::Config(format!("duplicate worker ID '{}'", id.0)));
            }

            let api_url = wc
                .api_url
                .clone()
                .unwrap_or_else(|| default_api_url_for_provider(&wc.provider));

            if wc.api_key.is_some() && wc.api_key_env.is_some() {
                return Err(FuguError::Config(format!(
                    "worker '{}' sets both api_key and api_key_env",
                    wc.id
                )));
            }
            let api_key = match wc.api_key_env.as_deref() {
                Some(name) if name.trim().is_empty() => {
                    return Err(FuguError::Config(format!(
                        "worker '{}' has an empty api_key_env",
                        wc.id
                    )))
                }
                Some(name) => Some(std::env::var(name).map_err(|_| {
                    FuguError::Config(format!(
                        "worker '{}' requires environment variable '{name}'",
                        wc.id
                    ))
                })?),
                None => wc.api_key.clone(),
            };

            let info = WorkerInfo {
                id: id.clone(),
                api_url,
                api_key,
                model_name: wc.model.clone(),
                provider: wc.provider.to_ascii_lowercase(),
                is_healthy: true,
                options: wc.options.clone(),
                backend: WorkerBackend::Http,
                limiter: Arc::new(Semaphore::new(config.max_concurrent)),
            };

            ordered_ids.push(id.clone());
            workers.insert(id, info);
        }

        let client = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(config.timeout_secs.min(30)))
            .timeout(std::time::Duration::from_secs(config.timeout_secs))
            .build()
            .map_err(|error| {
                FuguError::Config(format!("failed to build worker HTTP client: {error}"))
            })?;

        Ok(Self {
            workers,
            ordered_ids,
            client,
            local_qwen3: HashMap::new(),
        })
    }

    /// Build a pool from a flat list of IDs with mock/placeholder settings.
    ///
    /// Intended for unit tests and local development only.
    pub fn from_ids(ids: Vec<WorkerId>) -> Self {
        let mut workers = HashMap::new();
        let ordered_ids = ids.clone();

        for id in ids {
            let info = WorkerInfo {
                id: id.clone(),
                api_url: "http://localhost:8080".to_string(),
                api_key: Some("mock-api-key".to_string()),
                model_name: format!("mock-{}", id.0),
                provider: "mock".to_string(),
                is_healthy: true,
                options: HashMap::new(),
                backend: WorkerBackend::Mock,
                limiter: Arc::new(Semaphore::new(10)),
            };
            workers.insert(id, info);
        }

        Self {
            workers,
            ordered_ids,
            client: reqwest::Client::new(),
            local_qwen3: HashMap::new(),
        }
    }

    /// Build a real, API-free worker pool from local Qwen3 model directories.
    ///
    /// Router slots are assigned to model directories round-robin, matching
    /// OpenFugu's `agent_id % len(local_models)` behavior. Repeated slots share
    /// one loaded checkpoint and one concurrency limiter per model directory.
    pub fn from_local_qwen3(
        model_dirs: &[PathBuf],
        ids: Vec<WorkerId>,
        max_context: usize,
        max_concurrent_per_model: usize,
    ) -> Result<Self> {
        if model_dirs.is_empty() {
            return Err(FuguError::Config(
                "--local-models must contain at least one model directory".to_string(),
            ));
        }
        if ids.is_empty() {
            return Err(FuguError::Config(
                "local worker pool requires at least one router slot".to_string(),
            ));
        }
        if max_concurrent_per_model == 0 {
            return Err(FuguError::Config(
                "local model concurrency must be greater than zero".to_string(),
            ));
        }

        let mut loaded: HashMap<PathBuf, (Arc<LocalQwen3Generator>, Arc<Semaphore>)> =
            HashMap::new();
        for path in model_dirs {
            let key = normalized_local_path(path);
            if let std::collections::hash_map::Entry::Vacant(entry) = loaded.entry(key) {
                let generator = Arc::new(LocalQwen3Generator::load(entry.key(), max_context)?);
                entry.insert((
                    generator,
                    Arc::new(Semaphore::new(max_concurrent_per_model)),
                ));
            }
        }

        let mut workers = HashMap::with_capacity(ids.len());
        let mut local_qwen3 = HashMap::with_capacity(ids.len());
        for (index, id) in ids.iter().enumerate() {
            if id.0.trim().is_empty() {
                return Err(FuguError::Config(
                    "worker IDs must not be empty".to_string(),
                ));
            }
            if workers.contains_key(id) {
                return Err(FuguError::Config(format!("duplicate worker ID '{}'", id.0)));
            }
            let path = normalized_local_path(&model_dirs[index % model_dirs.len()]);
            let (generator, limiter) = loaded
                .get(&path)
                .expect("every normalized local model path was loaded");
            let model_name = path
                .file_name()
                .and_then(|value| value.to_str())
                .unwrap_or("qwen3-local")
                .to_string();
            let info = WorkerInfo {
                id: id.clone(),
                api_url: format!("local://{}", path.display()),
                api_key: None,
                model_name,
                provider: "local-qwen3".to_string(),
                is_healthy: true,
                options: HashMap::new(),
                backend: WorkerBackend::LocalQwen3,
                limiter: Arc::clone(limiter),
            };
            workers.insert(id.clone(), info);
            local_qwen3.insert(id.clone(), Arc::clone(generator));
        }

        Ok(Self {
            workers,
            ordered_ids: ids,
            client: reqwest::Client::new(),
            local_qwen3,
        })
    }

    // ── core API call ────────────────────────────────────────────────────

    /// Send a chat-completion request to the given worker and return the
    /// parsed [`WorkerResponse`].
    ///
    /// The method performs an HTTP POST to the worker's
    /// `{api_url}/v1/chat/completions` endpoint (OpenAI-compatible).
    pub async fn call(
        &self,
        worker_id: &WorkerId,
        messages: &[Message],
        max_tokens: Option<u32>,
    ) -> Result<WorkerResponse> {
        let options = GenerationOptions {
            max_tokens,
            ..GenerationOptions::default()
        };
        self.call_for_role(worker_id, AgentRole::Worker, messages, &options)
            .await
    }

    async fn call_for_role(
        &self,
        worker_id: &WorkerId,
        role: AgentRole,
        messages: &[Message],
        options: &GenerationOptions,
    ) -> Result<WorkerResponse> {
        // 1. Look up worker
        let worker = self
            .workers
            .get(worker_id)
            .ok_or_else(|| FuguError::InvalidWorkerId(worker_id.0.clone()))?;

        if !worker.is_healthy {
            return Err(FuguError::Worker(format!(
                "Worker {} is marked unhealthy and cannot receive requests",
                worker_id
            )));
        }

        let _permit = worker
            .limiter
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| FuguError::Worker(format!("worker {worker_id} limiter is closed")))?;

        match worker.backend {
            WorkerBackend::Mock => return Ok(mock_response(worker, role, messages)),
            WorkerBackend::LocalQwen3 => {
                let generator = self.local_qwen3.get(worker_id).ok_or_else(|| {
                    FuguError::Internal(format!(
                        "local Qwen3 generator for worker {worker_id} is missing"
                    ))
                })?;
                let max_new_tokens = options.max_tokens.unwrap_or(512) as usize;
                let mut content = generator.generate(messages, max_new_tokens).await?;
                truncate_at_stop(&mut content, options.stop.as_deref());
                return Ok(local_response(worker, role, messages, content));
            }
            WorkerBackend::Http => {}
        }

        // 2. Build the provider request. Anthropic's native Messages API is
        // not OpenAI-compatible, so it gets an explicit translation.
        let is_anthropic = worker.provider == "anthropic";
        let (url, body) = if is_anthropic {
            (
                anthropic_messages_url(&worker.api_url),
                build_anthropic_body(worker, messages, options)?,
            )
        } else {
            (
                chat_completions_url(&worker.api_url),
                build_openai_body(worker, messages, options)?,
            )
        };

        // 3. Reuse the pool's client (connection pooling + configured timeout).
        let mut request = self.client.post(&url).json(&body);

        if let Some(ref key) = worker.api_key {
            if is_anthropic {
                request = request
                    .header("x-api-key", key)
                    .header("anthropic-version", "2023-06-01");
            } else {
                request = request.bearer_auth(key);
            }
        }

        // 4. Execute request
        tracing::debug!(
            worker = %worker_id,
            model = %worker.model_name,
            url = %url,
            "Dispatching request to worker"
        );

        let response = request.send().await.map_err(|error| {
            tracing::debug!(worker = %worker_id, error = %error, "Worker request failed");
            if error.is_timeout() {
                FuguError::Timeout(format!("worker {worker_id} request timed out"))
            } else if error.is_connect() {
                FuguError::Worker(format!("worker {worker_id} connection failed"))
            } else {
                FuguError::Worker(format!("worker {worker_id} request failed"))
            }
        })?;

        // 5. Check HTTP status
        let status = response.status();
        if !status.is_success() {
            let error_text = response.text().await.unwrap_or_default();
            tracing::debug!(
                worker = %worker_id,
                status = %status,
                upstream_body = %error_text,
                "Worker returned a non-success response"
            );
            return Err(FuguError::Worker(format!(
                "worker {} returned upstream HTTP {}",
                worker_id, status
            )));
        }

        // 6. Parse the provider response into the common worker result.
        let response_json: serde_json::Value = response.json().await.map_err(|error| {
            tracing::debug!(worker = %worker_id, error = %error, "Invalid worker JSON response");
            FuguError::Worker(format!(
                "worker {} returned an invalid JSON response",
                worker_id
            ))
        })?;

        let result = if is_anthropic {
            parse_anthropic_response(response_json, worker_id, role)?
        } else {
            parse_openai_response(response_json, worker_id, role)?
        };

        tracing::debug!(
            worker = %worker_id,
            finish_reason = %result.finish_reason,
            prompt_tokens = result.usage.as_ref().map_or(0, |usage| usage.prompt_tokens),
            completion_tokens = result.usage.as_ref().map_or(0, |usage| usage.completion_tokens),
            "Received response from worker"
        );
        Ok(result)
    }

    /// Dispatch a request to a specific worker with a role-aware system prompt.
    ///
    /// This is the primary entry-point used by the Conductor. It wraps
    /// [`call`](Self::call) and attaches the role to the returned
    /// [`WorkerResponse`].
    pub async fn dispatch(
        &self,
        worker_id: &WorkerId,
        role: AgentRole,
        messages: &[Message],
    ) -> Result<WorkerResponse> {
        self.dispatch_with_options(worker_id, role, messages, &GenerationOptions::default())
            .await
    }

    /// Dispatch while forwarding request-scoped generation controls.
    pub async fn dispatch_with_options(
        &self,
        worker_id: &WorkerId,
        role: AgentRole,
        messages: &[Message],
        options: &GenerationOptions,
    ) -> Result<WorkerResponse> {
        self.call_for_role(worker_id, role, messages, options).await
    }

    // ── accessors ────────────────────────────────────────────────────────

    /// Return the IDs of every worker currently in the pool.
    pub fn list_workers(&self) -> Vec<WorkerId> {
        self.ordered_ids.clone()
    }

    /// Number of workers in the pool.
    pub fn worker_count(&self) -> usize {
        self.workers.len()
    }

    // ── health management ────────────────────────────────────────────────

    /// Mark a worker as healthy or unhealthy.
    pub fn set_healthy(&mut self, worker_id: &WorkerId, healthy: bool) -> Result<()> {
        let worker = self
            .workers
            .get_mut(worker_id)
            .ok_or_else(|| FuguError::InvalidWorkerId(worker_id.0.clone()))?;
        worker.is_healthy = healthy;
        Ok(())
    }

    /// Look up a worker's info by ID (read-only).
    pub fn get_worker(&self, worker_id: &WorkerId) -> Option<&WorkerInfo> {
        self.workers.get(worker_id)
    }
}

// ─── helpers ─────────────────────────────────────────────────────────────────

fn build_openai_body(
    worker: &WorkerInfo,
    messages: &[Message],
    options: &GenerationOptions,
) -> Result<serde_json::Value> {
    let mut body = serde_json::json!({
        "model": worker.model_name,
        "messages": messages,
        "stream": false,
    });
    if let Some(object) = body.as_object_mut() {
        for (key, value) in &worker.options {
            if !matches!(key.as_str(), "model" | "messages" | "stream") {
                object.insert(key.clone(), value.clone());
            }
        }
    }
    if let Some(max_tokens) = options.max_tokens {
        body["max_tokens"] = serde_json::json!(max_tokens);
    }
    if let Some(temperature) = options.temperature {
        body["temperature"] = serde_json::json!(temperature);
    }
    if let Some(top_p) = options.top_p {
        body["top_p"] = serde_json::json!(top_p);
    }
    if let Some(stop) = &options.stop {
        body["stop"] = serde_json::json!(stop);
    }
    if let Some(tools) = &options.tools {
        body["tools"] = serde_json::to_value(tools)?;
    }
    Ok(body)
}

fn build_anthropic_body(
    worker: &WorkerInfo,
    messages: &[Message],
    options: &GenerationOptions,
) -> Result<serde_json::Value> {
    let system = messages
        .iter()
        .filter(|message| message.role == Role::System)
        .map(|message| message.content.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    let provider_messages: Vec<serde_json::Value> = messages
        .iter()
        .filter(|message| message.role != Role::System)
        .map(|message| {
            let role = if message.role == Role::Assistant {
                "assistant"
            } else {
                "user"
            };
            serde_json::json!({ "role": role, "content": message.content })
        })
        .collect();
    let mut body = serde_json::json!({
        "model": worker.model_name,
        "max_tokens": 1024,
        "messages": provider_messages,
    });
    if !system.is_empty() {
        body["system"] = serde_json::json!(system);
    }
    if let Some(object) = body.as_object_mut() {
        for (key, value) in &worker.options {
            if !matches!(key.as_str(), "model" | "messages" | "system" | "stream") {
                object.insert(key.clone(), value.clone());
            }
        }
    }
    if let Some(max_tokens) = options.max_tokens {
        body["max_tokens"] = serde_json::json!(max_tokens);
    }
    if let Some(temperature) = options.temperature {
        body["temperature"] = serde_json::json!(temperature);
    }
    if let Some(top_p) = options.top_p {
        body["top_p"] = serde_json::json!(top_p);
    }
    if let Some(stop) = &options.stop {
        body["stop_sequences"] = serde_json::json!(stop);
    }
    if let Some(tools) = &options.tools {
        body["tools"] = serde_json::Value::Array(
            tools
                .iter()
                .map(|tool| {
                    serde_json::json!({
                        "name": tool.function.name,
                        "description": tool.function.description,
                        "input_schema": tool.function.parameters,
                    })
                })
                .collect(),
        );
    }
    Ok(body)
}

fn parse_openai_response(
    value: serde_json::Value,
    worker_id: &WorkerId,
    role: AgentRole,
) -> Result<WorkerResponse> {
    let choice = value
        .get("choices")
        .and_then(serde_json::Value::as_array)
        .and_then(|choices| choices.first())
        .ok_or_else(|| {
            FuguError::Worker(format!(
                "worker {worker_id} returned an empty choices array"
            ))
        })?;
    let message = choice.get("message").ok_or_else(|| {
        FuguError::Worker(format!("worker {worker_id} response has no choice.message"))
    })?;
    let content = extract_text_content(message.get("content")).ok_or_else(|| {
        let detail = if message.get("tool_calls").is_some() {
            "tool-call-only responses are not executable by the coordinator"
        } else {
            "choice.message.content is missing"
        };
        FuguError::Worker(format!("worker {worker_id}: {detail}"))
    })?;
    let usage = parse_usage(value.get("usage"), "prompt_tokens", "completion_tokens");
    Ok(WorkerResponse {
        content,
        worker_id: worker_id.clone(),
        role,
        usage,
        finish_reason: choice
            .get("finish_reason")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("stop")
            .to_string(),
    })
}

fn parse_anthropic_response(
    value: serde_json::Value,
    worker_id: &WorkerId,
    role: AgentRole,
) -> Result<WorkerResponse> {
    let content = value
        .get("content")
        .and_then(serde_json::Value::as_array)
        .map(|blocks| {
            blocks
                .iter()
                .filter(|block| block.get("type").and_then(serde_json::Value::as_str) == Some("text"))
                .filter_map(|block| block.get("text").and_then(serde_json::Value::as_str))
                .collect::<Vec<_>>()
                .join("")
        })
        .filter(|content| !content.is_empty())
        .ok_or_else(|| {
            FuguError::Worker(format!(
                "worker {worker_id} returned no text content; tool-use-only Anthropic responses are not executable by the coordinator"
            ))
        })?;
    let usage = parse_usage(value.get("usage"), "input_tokens", "output_tokens");
    let finish_reason = match value.get("stop_reason").and_then(serde_json::Value::as_str) {
        Some("max_tokens") => "length",
        Some("tool_use") => "tool_calls",
        _ => "stop",
    };
    Ok(WorkerResponse {
        content,
        worker_id: worker_id.clone(),
        role,
        usage,
        finish_reason: finish_reason.to_string(),
    })
}

fn extract_text_content(value: Option<&serde_json::Value>) -> Option<String> {
    match value? {
        serde_json::Value::String(text) => Some(text.clone()),
        serde_json::Value::Array(parts) => {
            let text = parts
                .iter()
                .filter_map(|part| part.get("text").and_then(serde_json::Value::as_str))
                .collect::<Vec<_>>()
                .join("");
            (!text.is_empty()).then_some(text)
        }
        _ => None,
    }
}

fn parse_usage(
    value: Option<&serde_json::Value>,
    prompt_field: &str,
    completion_field: &str,
) -> Option<Usage> {
    let value = value?;
    let prompt_tokens = json_u32(value.get(prompt_field));
    let completion_tokens = json_u32(value.get(completion_field));
    Some(Usage {
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens.saturating_add(completion_tokens),
    })
}

fn json_u32(value: Option<&serde_json::Value>) -> u32 {
    value
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0)
        .min(u32::MAX as u64) as u32
}

/// Pick a reasonable default base URL when the config omits one.
fn default_api_url_for_provider(provider: &str) -> String {
    match provider.to_ascii_lowercase().as_str() {
        "openai" => "https://api.openai.com/v1".to_string(),
        "anthropic" => "https://api.anthropic.com/v1".to_string(),
        "gemini" | "google" => {
            "https://generativelanguage.googleapis.com/v1beta/openai".to_string()
        }
        "mistral" => "https://api.mistral.ai/v1".to_string(),
        "together" => "https://api.together.xyz/v1".to_string(),
        "groq" => "https://api.groq.com/openai/v1".to_string(),
        "deepseek" => "https://api.deepseek.com/v1".to_string(),
        "openrouter" => "https://openrouter.ai/api/v1".to_string(),
        _ => "http://localhost:8080".to_string(),
    }
}

fn chat_completions_url(base: &str) -> String {
    let base = base.trim_end_matches('/');
    if base.ends_with("/v1") || base.ends_with("/v1beta/openai") {
        format!("{base}/chat/completions")
    } else {
        format!("{base}/v1/chat/completions")
    }
}

fn anthropic_messages_url(base: &str) -> String {
    let base = base.trim_end_matches('/');
    if base.ends_with("/v1/messages") {
        base.to_string()
    } else if base.ends_with("/v1") {
        format!("{base}/messages")
    } else {
        format!("{base}/v1/messages")
    }
}

fn normalized_local_path(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

fn truncate_at_stop(content: &mut String, stops: Option<&[String]>) {
    let Some(index) = stops
        .into_iter()
        .flatten()
        .filter(|stop| !stop.is_empty())
        .filter_map(|stop| content.find(stop))
        .min()
    else {
        return;
    };
    content.truncate(index);
}

fn local_response(
    worker: &WorkerInfo,
    role: AgentRole,
    messages: &[Message],
    content: String,
) -> WorkerResponse {
    let prompt_chars: usize = messages.iter().map(|message| message.content.len()).sum();
    let usage = Usage {
        prompt_tokens: (prompt_chars / 4) as u32,
        completion_tokens: (content.len() / 4) as u32,
        total_tokens: ((prompt_chars + content.len()) / 4) as u32,
    };
    WorkerResponse {
        content,
        worker_id: worker.id.clone(),
        role,
        usage: Some(usage),
        finish_reason: "stop".to_string(),
    }
}

fn mock_response(worker: &WorkerInfo, role: AgentRole, messages: &[Message]) -> WorkerResponse {
    let content = match role {
        AgentRole::Worker => format!("[{}] concrete work toward the solution.", worker.id),
        AgentRole::Thinker => "Analysis: decompose, solve, then verify.\n\
             <suggestion>break the task into steps and check the result</suggestion>\n\
             <suggested_role>solver</suggested_role>"
            .to_string(),
        AgentRole::Verifier => "ACCEPT — solution is complete.".to_string(),
    };
    let prompt_chars: usize = messages.iter().map(|message| message.content.len()).sum();
    let usage = Usage {
        prompt_tokens: (prompt_chars / 4) as u32,
        completion_tokens: (content.len() / 4) as u32,
        total_tokens: ((prompt_chars + content.len()) / 4) as u32,
    };
    WorkerResponse {
        content,
        worker_id: worker.id.clone(),
        role,
        usage: Some(usage),
        finish_reason: "stop".to_string(),
    }
}

// ─── tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_from_ids_creates_correct_count() {
        let ids = vec![
            WorkerId("gpt-4o".into()),
            WorkerId("claude-3-opus".into()),
            WorkerId("gemini-pro".into()),
        ];
        let pool = WorkerPool::from_ids(ids);

        assert_eq!(pool.worker_count(), 3);
    }

    #[test]
    fn test_list_workers_returns_all_ids() {
        let ids = vec![WorkerId("alpha".into()), WorkerId("beta".into())];
        let pool = WorkerPool::from_ids(ids.clone());
        let mut listed = pool.list_workers();
        listed.sort_by(|a, b| a.0.cmp(&b.0));

        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].0, "alpha");
        assert_eq!(listed[1].0, "beta");
    }

    #[test]
    fn test_get_worker_returns_info() {
        let pool = WorkerPool::from_ids(vec![WorkerId("w1".into())]);
        let info = pool.get_worker(&WorkerId("w1".into()));

        assert!(info.is_some());
        let info = info.unwrap();
        assert_eq!(info.model_name, "mock-w1");
        assert!(info.is_healthy);
    }

    #[test]
    fn test_get_worker_missing_returns_none() {
        let pool = WorkerPool::from_ids(vec![WorkerId("w1".into())]);
        assert!(pool.get_worker(&WorkerId("nonexistent".into())).is_none());
    }

    #[test]
    fn test_set_healthy() {
        let mut pool = WorkerPool::from_ids(vec![WorkerId("w1".into())]);

        pool.set_healthy(&WorkerId("w1".into()), false).unwrap();
        assert!(!pool.get_worker(&WorkerId("w1".into())).unwrap().is_healthy);

        pool.set_healthy(&WorkerId("w1".into()), true).unwrap();
        assert!(pool.get_worker(&WorkerId("w1".into())).unwrap().is_healthy);
    }

    #[test]
    fn test_set_healthy_invalid_id() {
        let mut pool = WorkerPool::from_ids(vec![]);
        let result = pool.set_healthy(&WorkerId("nope".into()), true);
        assert!(result.is_err());
    }

    #[test]
    fn test_new_from_config() {
        let config = WorkersConfig {
            pool: vec![
                crate::config::WorkerConfig {
                    id: "openai-1".into(),
                    name: "OpenAI GPT-4o".into(),
                    provider: "openai".into(),
                    model: "gpt-4o".into(),
                    api_url: None,
                    api_key: Some("sk-test".into()),
                    api_key_env: None,
                    options: HashMap::new(),
                },
                crate::config::WorkerConfig {
                    id: "local-1".into(),
                    name: "Local Llama".into(),
                    provider: "ollama".into(),
                    model: "llama3".into(),
                    api_url: Some("http://localhost:11434".into()),
                    api_key: None,
                    api_key_env: None,
                    options: HashMap::new(),
                },
            ],
            timeout_secs: 30,
            max_concurrent: 5,
        };

        let pool = WorkerPool::new(&config).unwrap();
        assert_eq!(pool.worker_count(), 2);

        // OpenAI worker should get default URL
        let openai = pool.get_worker(&WorkerId("openai-1".into())).unwrap();
        assert_eq!(openai.api_url, "https://api.openai.com/v1");
        assert_eq!(openai.model_name, "gpt-4o");

        // Local worker should keep its explicit URL
        let local = pool.get_worker(&WorkerId("local-1".into())).unwrap();
        assert_eq!(local.api_url, "http://localhost:11434");
    }

    #[tokio::test]
    async fn test_call_invalid_worker_returns_error() {
        let pool = WorkerPool::from_ids(vec![WorkerId("w1".into())]);
        let result = pool
            .call(
                &WorkerId("nonexistent".into()),
                &[Message::user("hello")],
                None,
            )
            .await;

        assert!(result.is_err());
        let err_msg = format!("{}", result.unwrap_err());
        assert!(err_msg.contains("nonexistent"));
    }

    #[tokio::test]
    async fn test_call_unhealthy_worker_returns_error() {
        let mut pool = WorkerPool::from_ids(vec![WorkerId("w1".into())]);
        pool.set_healthy(&WorkerId("w1".into()), false).unwrap();

        let result = pool
            .call(&WorkerId("w1".into()), &[Message::user("hello")], None)
            .await;

        assert!(result.is_err());
        let err_msg = format!("{}", result.unwrap_err());
        assert!(err_msg.contains("unhealthy"));
    }

    #[tokio::test]
    async fn test_mock_pool_is_in_process() {
        let pool = WorkerPool::from_ids(vec![WorkerId("mock-0".into())]);
        let response = pool
            .dispatch(
                &WorkerId("mock-0".into()),
                AgentRole::Thinker,
                &[Message::user("hello")],
            )
            .await
            .unwrap();
        assert!(response.content.contains("<suggestion>"));
        assert_eq!(response.role, AgentRole::Thinker);
    }

    #[test]
    fn test_chat_completion_url_normalization() {
        assert_eq!(
            chat_completions_url("https://api.openai.com/v1"),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_url("http://localhost:11434"),
            "http://localhost:11434/v1/chat/completions"
        );
        assert_eq!(
            anthropic_messages_url("https://api.anthropic.com/v1"),
            "https://api.anthropic.com/v1/messages"
        );
    }

    #[test]
    fn request_controls_override_worker_defaults() {
        let mut options = HashMap::new();
        options.insert("max_tokens".to_string(), serde_json::json!(999));
        options.insert("temperature".to_string(), serde_json::json!(1.5));
        let worker = WorkerInfo {
            id: WorkerId("w".into()),
            api_url: "https://example.test/v1".into(),
            api_key: None,
            model_name: "model".into(),
            provider: "openai".into(),
            is_healthy: true,
            options,
            backend: WorkerBackend::Http,
            limiter: Arc::new(Semaphore::new(1)),
        };
        let body = build_openai_body(
            &worker,
            &[Message::user("hello")],
            &GenerationOptions {
                max_tokens: Some(7),
                temperature: Some(0.2),
                ..GenerationOptions::default()
            },
        )
        .unwrap();
        assert_eq!(body["max_tokens"], 7);
        assert!(
            (body["temperature"].as_f64().unwrap() - 0.2).abs() < 1e-6,
            "request temperature should override the worker default"
        );
    }

    #[test]
    fn anthropic_translation_and_response_parsing() {
        let worker = WorkerInfo {
            id: WorkerId("claude".into()),
            api_url: "https://api.anthropic.com/v1".into(),
            api_key: None,
            model_name: "claude-test".into(),
            provider: "anthropic".into(),
            is_healthy: true,
            options: HashMap::new(),
            backend: WorkerBackend::Http,
            limiter: Arc::new(Semaphore::new(1)),
        };
        let body = build_anthropic_body(
            &worker,
            &[Message::system("rules"), Message::user("hello")],
            &GenerationOptions {
                max_tokens: Some(12),
                stop: Some(vec!["END".into()]),
                ..GenerationOptions::default()
            },
        )
        .unwrap();
        assert_eq!(body["system"], "rules");
        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["max_tokens"], 12);
        assert_eq!(body["stop_sequences"][0], "END");

        let parsed = parse_anthropic_response(
            serde_json::json!({
                "content": [
                    {"type": "text", "text": "hello "},
                    {"type": "text", "text": "world"}
                ],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 4, "output_tokens": 2}
            }),
            &worker.id,
            AgentRole::Worker,
        )
        .unwrap();
        assert_eq!(parsed.content, "hello world");
        assert_eq!(parsed.usage.unwrap().total_tokens, 6);
        assert_eq!(parsed.finish_reason, "stop");
    }

    #[test]
    fn openai_response_parser_accepts_content_parts_and_optional_usage() {
        let parsed = parse_openai_response(
            serde_json::json!({
                "choices": [{
                    "message": {"content": [{"type": "text", "text": "answer"}]},
                    "finish_reason": null
                }]
            }),
            &WorkerId("w".into()),
            AgentRole::Thinker,
        )
        .unwrap();
        assert_eq!(parsed.content, "answer");
        assert!(parsed.usage.is_none());
        assert_eq!(parsed.finish_reason, "stop");
    }

    #[test]
    fn stop_sequences_truncate_local_output_at_the_earliest_match() {
        let mut content = "alpha STOP beta END gamma".to_string();
        truncate_at_stop(&mut content, Some(&["END".to_string(), "STOP".to_string()]));
        assert_eq!(content, "alpha ");
    }

    #[test]
    fn test_duplicate_worker_ids_are_rejected() {
        let worker = crate::config::WorkerConfig {
            id: "same".into(),
            name: "same".into(),
            provider: "openai".into(),
            model: "m".into(),
            api_url: None,
            api_key: None,
            api_key_env: None,
            options: HashMap::new(),
        };
        let config = WorkersConfig {
            pool: vec![worker.clone(), worker],
            ..WorkersConfig::default()
        };
        assert!(WorkerPool::new(&config).is_err());
    }
}
