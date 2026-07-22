//! HTTP server exposing an OpenAI-compatible API backed by the FuguFork conductor.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::stream::{self, Stream, StreamExt};
use serde_json::json;
use tokio::sync::Semaphore;
use tower_http::cors::CorsLayer;
use tracing::{error, info, warn};

use crate::conductor::Conductor;
use crate::config::ServerConfig;
use crate::error::FuguError;
use crate::types::*;

// ---------------------------------------------------------------------------
// Application state
// ---------------------------------------------------------------------------

/// Shared state threaded through every handler via axum's `State` extractor.
#[derive(Clone)]
pub struct AppState {
    pub conductor: Arc<Conductor>,
    request_timeout: Duration,
    inflight: Arc<Semaphore>,
    auth_token: Option<Arc<str>>,
}

// ---------------------------------------------------------------------------
// Public entry-point
// ---------------------------------------------------------------------------

/// Build the axum [`Router`] with all routes wired up.
///
/// The returned router is ready to be served — callers only need to bind it
/// to a socket address (e.g. via `axum::serve`).
pub fn create_app(conductor: Arc<Conductor>) -> Router {
    create_app_with_config(conductor, &ServerConfig::default())
        .expect("default server configuration is valid")
}

/// Build the HTTP application with production timeout/concurrency/CORS policy.
pub fn create_app_with_config(
    conductor: Arc<Conductor>,
    config: &ServerConfig,
) -> crate::Result<Router> {
    let auth_token = match config.api_key_env.as_deref() {
        Some(name) => Some(std::env::var(name).map_err(|_| {
            FuguError::Config(format!(
                "server.api_key_env names '{name}', but that environment variable is unset"
            ))
        })?),
        None => std::env::var("FUGUFORK_API_KEY").ok(),
    }
    .filter(|token| !token.is_empty())
    .map(Arc::<str>::from);
    if auth_token.is_none() {
        warn!("/v1 endpoints are unauthenticated; set FUGUFORK_API_KEY before exposing the server");
    }
    let state = AppState {
        conductor,
        request_timeout: Duration::from_secs(config.timeout_secs),
        inflight: Arc::new(Semaphore::new(config.max_inflight.max(1))),
        auth_token,
    };

    let app = Router::new()
        .route("/health", get(health_check))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state);
    if config.enable_cors {
        Ok(app.layer(CorsLayer::very_permissive()))
    } else {
        Ok(app)
    }
}

// ---------------------------------------------------------------------------
// Error → HTTP response mapping
// ---------------------------------------------------------------------------

/// Convert a [`FuguError`] into an appropriate HTTP status code and JSON body.
fn error_to_response(err: &FuguError) -> (StatusCode, serde_json::Value) {
    let (status, error_type) = match err {
        FuguError::Config(_) => (StatusCode::INTERNAL_SERVER_ERROR, "config_error"),
        FuguError::ModelInference(_) => (StatusCode::BAD_GATEWAY, "model_error"),
        FuguError::Worker(_) => (StatusCode::BAD_GATEWAY, "worker_error"),
        FuguError::Router(_) => (StatusCode::INTERNAL_SERVER_ERROR, "router_error"),
        FuguError::Conductor(_) => (StatusCode::INTERNAL_SERVER_ERROR, "conductor_error"),
        FuguError::Server(_) => (StatusCode::INTERNAL_SERVER_ERROR, "server_error"),
        FuguError::InvalidRequest(_) => (StatusCode::BAD_REQUEST, "invalid_request"),
        FuguError::Unauthorized => (StatusCode::UNAUTHORIZED, "unauthorized"),
        FuguError::Http(_) => (StatusCode::BAD_GATEWAY, "upstream_error"),
        FuguError::Json(_) => (StatusCode::BAD_REQUEST, "invalid_request"),
        FuguError::Io(_) => (StatusCode::INTERNAL_SERVER_ERROR, "io_error"),
        FuguError::PoolExhausted => (StatusCode::TOO_MANY_REQUESTS, "pool_exhausted"),
        FuguError::InvalidWorkerId(_) => (StatusCode::BAD_REQUEST, "invalid_worker"),
        FuguError::Timeout(_) => (StatusCode::GATEWAY_TIMEOUT, "timeout"),
        FuguError::Internal(_) => (StatusCode::INTERNAL_SERVER_ERROR, "internal_error"),
    };

    let body = json!({
        "error": {
            "message": err.to_string(),
            "type": error_type,
            "code": status.as_u16(),
        }
    });

    (status, body)
}

/// Convenience wrapper so handlers can use `?` and have errors turned into JSON
/// responses automatically.
struct AppError(FuguError);

impl From<FuguError> for AppError {
    fn from(e: FuguError) -> Self {
        Self(e)
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let (status, body) = error_to_response(&self.0);
        error!(error = %self.0, "Request failed");
        (status, Json(body)).into_response()
    }
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

/// `GET /health` — simple liveness probe.
async fn health_check() -> impl IntoResponse {
    Json(json!({
        "status": "ok",
        "service": "fugufork",
    }))
}

/// `GET /v1/models` — list available models.
///
/// Returns models in the OpenAI-compatible format so that clients like
/// `openai-python` can discover what's available.
async fn list_models(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<impl IntoResponse, AppError> {
    authorize(&state, &headers)?;
    // The worker pool is an implementation detail. Expose one orchestrated
    // model, matching the product surface and avoiding provider disclosure.
    let data = vec![json!({
        "id": "fugufork",
        "object": "model",
        "created": chrono::Utc::now().timestamp(),
        "owned_by": "fugufork",
    })];

    Ok(Json(json!({
        "object": "list",
        "data": data,
    })))
}

/// `POST /v1/chat/completions` — OpenAI-compatible chat completion endpoint.
///
/// Supports both regular (blocking) and streaming (SSE) modes depending on the
/// `stream` field of the request body.
async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(request): Json<ChatCompletionRequest>,
) -> Result<Response, AppError> {
    authorize(&state, &headers)?;
    validate_request(&request, state.conductor.available_models().len())?;
    info!(
        model = %request.model,
        num_messages = request.messages.len(),
        stream = request.stream,
        "Chat completion request"
    );

    let _permit = state
        .inflight
        .clone()
        .try_acquire_owned()
        .map_err(|_| AppError(FuguError::PoolExhausted))?;
    let timeout = state.request_timeout;
    let result = if request.stream {
        tokio::time::timeout(timeout, handle_streaming(state, request)).await
    } else {
        tokio::time::timeout(timeout, handle_non_streaming(state, request)).await
    };
    result.map_err(|_| {
        AppError(FuguError::Timeout(format!(
            "orchestration exceeded {} seconds",
            timeout.as_secs()
        )))
    })?
}

fn authorize(state: &AppState, headers: &HeaderMap) -> Result<(), AppError> {
    let Some(expected) = state.auth_token.as_deref() else {
        return Ok(());
    };
    let provided = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "));
    if provided.is_some_and(|provided| constant_time_eq(provided.as_bytes(), expected.as_bytes())) {
        Ok(())
    } else {
        Err(AppError(FuguError::Unauthorized))
    }
}

fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    left.iter()
        .zip(right)
        .fold(0u8, |diff, (a, b)| diff | (a ^ b))
        == 0
}

// ---------------------------------------------------------------------------
// Non-streaming response
// ---------------------------------------------------------------------------

async fn handle_non_streaming(
    state: AppState,
    request: ChatCompletionRequest,
) -> Result<Response, AppError> {
    let generation = GenerationOptions::from(&request);
    if is_perstep(&request) {
        let result = state
            .conductor
            .coordinate_perstep_with_options(
                &request.messages,
                None,
                request.agent_mask.as_ref(),
                &generation,
                true,
            )
            .await?;
        let response = build_perstep_response(&request.model, &result);
        return Ok(Json(response).into_response());
    }

    let result = state
        .conductor
        .orchestrate_with_options(&request.messages, None, &generation)
        .await?;

    let response = build_completion_response(&request.model, &result);

    Ok(Json(response).into_response())
}

/// Whether to use the faithful per-step coordinator.
///
/// Per-step is the default, as in upstream OpenFugu. `coordinator: "classic"`
/// remains an explicit compatibility escape hatch for the earlier Rust loop.
fn is_perstep(request: &ChatCompletionRequest) -> bool {
    request
        .coordinator
        .as_deref()
        .map(|c| {
            let c = c.trim().to_lowercase();
            c != "classic" && c != "legacy" && c != "orchestrate"
        })
        .unwrap_or(true)
}

/// Construct a [`ChatCompletionResponse`] from a per-step [`RunResult`].
fn build_perstep_response(model: &str, result: &RunResult) -> ChatCompletionResponse {
    let id = format!("fugufork-{}", uuid::Uuid::new_v4());
    let created = chrono::Utc::now().timestamp();
    let accepted = result.terminated_by == TerminationReason::VerifierAccept;

    let prompt_tokens = result
        .turns
        .iter()
        .filter_map(|turn| turn.usage.as_ref())
        .map(|usage| usage.prompt_tokens)
        .sum();
    let completion_tokens = result
        .turns
        .iter()
        .filter_map(|turn| turn.usage.as_ref())
        .map(|usage| usage.completion_tokens)
        .sum();
    let usage = if prompt_tokens == 0 && completion_tokens == 0 {
        let completion_tokens = (result.final_text.len() as u32) / 4;
        Usage {
            prompt_tokens: 0,
            completion_tokens,
            total_tokens: completion_tokens,
        }
    } else {
        Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens.saturating_add(completion_tokens),
        }
    };

    ChatCompletionResponse {
        id,
        object: "chat.completion".to_string(),
        created,
        model: model.to_string(),
        choices: vec![Choice {
            index: 0,
            message: Message::assistant(&result.final_text),
            finish_reason: if accepted { "stop" } else { "length" }.to_string(),
        }],
        usage,
    }
}

/// Construct a full [`ChatCompletionResponse`] from an [`OrchestrationResult`].
fn build_completion_response(model: &str, result: &OrchestrationResult) -> ChatCompletionResponse {
    let id = format!("fugufork-{}", uuid::Uuid::new_v4());
    let created = chrono::Utc::now().timestamp();

    let usage = estimate_usage(result);

    ChatCompletionResponse {
        id,
        object: "chat.completion".to_string(),
        created,
        model: model.to_string(),
        choices: vec![Choice {
            index: 0,
            message: Message::assistant(&result.final_response),
            finish_reason: if result.accepted { "stop" } else { "length" }.to_string(),
        }],
        usage,
    }
}

/// Best-effort token usage estimation.
///
/// If the orchestration result carries per-turn usage we sum it; otherwise we
/// fall back to a rough word-based heuristic.
fn estimate_usage(result: &OrchestrationResult) -> Usage {
    let total_from_turns: u32 = result
        .turns
        .iter()
        .filter_map(|t| t.response.usage.as_ref())
        .map(|u| u.total_tokens)
        .sum();

    if total_from_turns > 0 {
        let prompt_tokens: u32 = result
            .turns
            .iter()
            .filter_map(|t| t.response.usage.as_ref())
            .map(|u| u.prompt_tokens)
            .sum();
        let completion_tokens: u32 = result
            .turns
            .iter()
            .filter_map(|t| t.response.usage.as_ref())
            .map(|u| u.completion_tokens)
            .sum();

        Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        }
    } else {
        // Rough heuristic: ~4 chars per token.
        let completion_tokens = (result.final_response.len() as u32) / 4;
        Usage {
            prompt_tokens: result.total_tokens.saturating_sub(completion_tokens),
            completion_tokens,
            total_tokens: result.total_tokens,
        }
    }
}

// ---------------------------------------------------------------------------
// Streaming (SSE) response
// ---------------------------------------------------------------------------

async fn handle_streaming(
    state: AppState,
    request: ChatCompletionRequest,
) -> Result<Response, AppError> {
    let generation = GenerationOptions::from(&request);
    let (full_text, accepted) = if is_perstep(&request) {
        let result = state
            .conductor
            .coordinate_perstep_with_options(
                &request.messages,
                None,
                request.agent_mask.as_ref(),
                &generation,
                true,
            )
            .await?;
        let accepted = result.terminated_by == TerminationReason::VerifierAccept;
        (result.final_text, accepted)
    } else {
        let result = state
            .conductor
            .orchestrate_with_options(&request.messages, None, &generation)
            .await?;
        (result.final_response, result.accepted)
    };

    let id = format!("fugufork-{}", uuid::Uuid::new_v4());
    let created = chrono::Utc::now().timestamp();
    let model = request.model.clone();

    // Build a stream of SSE events from the completed result.
    let sse_stream = build_sse_stream(id, created, model, full_text, accepted);

    Ok(Sse::new(sse_stream)
        .keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(15))
                .text("keep-alive"),
        )
        .into_response())
}

fn validate_request(request: &ChatCompletionRequest, worker_count: usize) -> Result<(), AppError> {
    if request.model.trim().is_empty() {
        return Err(AppError(FuguError::InvalidRequest(
            "model must not be empty".to_string(),
        )));
    }
    if request.messages.is_empty() {
        return Err(AppError(FuguError::InvalidRequest(
            "messages must not be empty".to_string(),
        )));
    }
    if !request
        .messages
        .iter()
        .any(|message| message.role == Role::User)
    {
        return Err(AppError(FuguError::InvalidRequest(
            "messages must contain at least one user message".to_string(),
        )));
    }
    if !request.temperature.is_finite() || !(0.0..=2.0).contains(&request.temperature) {
        return Err(AppError(FuguError::InvalidRequest(
            "temperature must be finite and between 0 and 2".to_string(),
        )));
    }
    if let Some(top_p) = request.top_p {
        if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) {
            return Err(AppError(FuguError::InvalidRequest(
                "top_p must be finite and between 0 and 1".to_string(),
            )));
        }
    }
    if request.max_tokens == Some(0) {
        return Err(AppError(FuguError::InvalidRequest(
            "max_tokens must be greater than zero".to_string(),
        )));
    }
    if let Some(mask) = request.agent_mask.as_ref() {
        if mask.len() != worker_count {
            return Err(AppError(FuguError::InvalidRequest(format!(
                "agent_mask length {} must equal worker count {worker_count}",
                mask.len()
            ))));
        }
        if !mask.iter().any(|available| *available) {
            return Err(AppError(FuguError::InvalidRequest(
                "agent_mask must enable at least one worker".to_string(),
            )));
        }
    }
    if let Some(mode) = request.coordinator.as_deref() {
        let mode = mode.trim().to_ascii_lowercase();
        if !matches!(
            mode.as_str(),
            "perstep" | "per-step" | "per_step" | "classic" | "legacy" | "orchestrate"
        ) {
            return Err(AppError(FuguError::InvalidRequest(format!(
                "unknown coordinator mode '{mode}'"
            ))));
        }
    }
    Ok(())
}

/// Create a [`Stream`] of SSE [`Event`]s that replays a completed
/// [`OrchestrationResult`] in word-sized chunks — similar to how OpenAI
/// streams completions.
fn build_sse_stream(
    id: String,
    created: i64,
    model: String,
    full_text: String,
    accepted: bool,
) -> impl Stream<Item = Result<Event, Infallible>> {
    let finish_reason = if accepted { "stop" } else { "length" };

    // 1. Opening chunk with the role.
    let role_chunk = ChatCompletionChunk {
        id: id.clone(),
        object: "chat.completion.chunk".to_string(),
        created,
        model: model.clone(),
        choices: vec![ChunkChoice {
            index: 0,
            delta: Delta {
                role: Some(Role::Assistant),
                content: None,
                tool_calls: None,
            },
            finish_reason: None,
        }],
    };

    // 2. Content chunks — split on word boundaries.
    let words: Vec<String> = full_text
        .split_inclusive(' ')
        .map(|s| s.to_string())
        .collect();

    let content_chunks: Vec<ChatCompletionChunk> = words
        .into_iter()
        .map(|word| ChatCompletionChunk {
            id: id.clone(),
            object: "chat.completion.chunk".to_string(),
            created,
            model: model.clone(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: Delta {
                    role: None,
                    content: Some(word),
                    tool_calls: None,
                },
                finish_reason: None,
            }],
        })
        .collect();

    // 3. Final chunk with finish_reason.
    let final_chunk = ChatCompletionChunk {
        id: id.clone(),
        object: "chat.completion.chunk".to_string(),
        created,
        model: model.clone(),
        choices: vec![ChunkChoice {
            index: 0,
            delta: Delta {
                role: None,
                content: None,
                tool_calls: None,
            },
            finish_reason: Some(finish_reason.to_string()),
        }],
    };

    // Chain everything together and map to SSE Events.
    let all_chunks: Vec<ChatCompletionChunk> = {
        let mut v = Vec::with_capacity(content_chunks.len() + 2);
        v.push(role_chunk);
        v.extend(content_chunks);
        v.push(final_chunk);
        v
    };

    stream::iter(all_chunks.into_iter().map(|chunk| {
        let data = serde_json::to_string(&chunk).unwrap_or_default();
        Ok(Event::default().data(data))
    }))
    .chain(stream::once(async {
        // OpenAI sends a `[DONE]` sentinel at the end.
        Ok(Event::default().data("[DONE]"))
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: "fugufork".to_string(),
            messages: vec![Message::user("hello")],
            temperature: 0.7,
            max_tokens: Some(128),
            stream: false,
            top_p: None,
            stop: None,
            tools: None,
            coordinator: None,
            agent_mask: None,
        }
    }

    #[test]
    fn perstep_is_default_and_classic_is_opt_in() {
        let mut value = request();
        assert!(is_perstep(&value));
        value.coordinator = Some("classic".to_string());
        assert!(!is_perstep(&value));
        value.coordinator = Some("per-step".to_string());
        assert!(is_perstep(&value));
    }

    #[test]
    fn request_validation_rejects_bad_controls() {
        let mut value = request();
        value.temperature = f32::NAN;
        assert!(validate_request(&value, 7).is_err());

        let mut value = request();
        value.top_p = Some(1.5);
        assert!(validate_request(&value, 7).is_err());

        let mut value = request();
        value.coordinator = Some("mystery".to_string());
        assert!(validate_request(&value, 7).is_err());

        let mut value = request();
        value.agent_mask = Some(vec![true; 6]);
        assert!(validate_request(&value, 7).is_err());

        let mut value = request();
        value.agent_mask = Some(vec![false; 7]);
        assert!(validate_request(&value, 7).is_err());
    }

    #[test]
    fn bearer_comparison_matches_only_exact_tokens() {
        assert!(constant_time_eq(b"secret", b"secret"));
        assert!(!constant_time_eq(b"secret", b"Secret"));
        assert!(!constant_time_eq(b"secret", b"secret-longer"));
    }
}
