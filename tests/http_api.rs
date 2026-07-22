//! End-to-end tests for the OpenAI-compatible HTTP surface.
//!
//! These drive the real `axum::Router` returned by `create_app_with_config`,
//! so routing, auth, extraction, and serialization are all exercised together.
//! The worker pool is built with `WorkerPool::from_ids`, which uses
//! `WorkerBackend::Mock` and therefore never touches the network — the whole
//! file runs offline and deterministically.

use std::sync::Arc;

use axum::{
    body::Body,
    http::{header, Request, StatusCode},
    Router,
};
use fugufork::{
    conductor::Conductor,
    config::{ConductorConfig, RouterConfig, ServerConfig},
    server::create_app_with_config,
    types::WorkerId,
    workers::WorkerPool,
    TrinityRouter,
};
use serde_json::{json, Value};
use tower::ServiceExt; // for `oneshot`

fn worker_ids() -> Vec<WorkerId> {
    vec![
        WorkerId("gpt-5".to_string()),
        WorkerId("claude-opus".to_string()),
        WorkerId("gemini-pro".to_string()),
    ]
}

/// Build the app under test. `api_key_env` names the environment variable the
/// server should read the bearer token from (each test uses its own name so
/// parallel tests cannot race on the process environment).
/// Router config sized to the test pool. `num_workers` must match the ordered
/// pool length or `load_with_worker_ids` rejects the pair outright.
fn router_config() -> RouterConfig {
    RouterConfig {
        num_workers: worker_ids().len(),
        ..RouterConfig::default()
    }
}

fn test_app(api_key_env: Option<&str>) -> Router {
    let ids = worker_ids();
    let workers = WorkerPool::from_ids(ids.clone());
    let router = TrinityRouter::load_with_worker_ids(&router_config(), ids)
        .expect("router falls back to random weights when no checkpoint is present");
    let conductor = Conductor::new(router, workers, ConductorConfig::default());

    let config = ServerConfig {
        api_key_env: api_key_env.map(|s| s.to_string()),
        ..ServerConfig::default()
    };
    create_app_with_config(Arc::new(conductor), &config).expect("server config is valid")
}

async fn body_json(response: axum::response::Response) -> Value {
    let bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .expect("response body is readable");
    serde_json::from_slice(&bytes).expect("response body is valid JSON")
}

fn get(path: &str) -> Request<Body> {
    Request::builder()
        .uri(path)
        .body(Body::empty())
        .expect("valid request")
}

fn post_json(path: &str, payload: &Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(payload.to_string()))
        .expect("valid request")
}

fn chat_payload() -> Value {
    json!({
        "model": "fugu",
        "messages": [{ "role": "user", "content": "What is the capital of France?" }]
    })
}

// ---------------------------------------------------------------- basic routes

#[tokio::test]
async fn health_reports_ok() {
    let response = test_app(None)
        .oneshot(get("/health"))
        .await
        .expect("request completes");
    assert_eq!(response.status(), StatusCode::OK);
}

/// The worker pool is deliberately an implementation detail: `/v1/models`
/// advertises the single orchestrated model, so callers treat FuguFork as
/// "one model that commands all models".
#[tokio::test]
async fn models_endpoint_advertises_a_single_orchestrated_model() {
    let response = test_app(None)
        .oneshot(get("/v1/models"))
        .await
        .expect("request completes");
    assert_eq!(response.status(), StatusCode::OK);

    let body = body_json(response).await;
    assert_eq!(body["object"], "list");

    let data = body["data"]
        .as_array()
        .expect("OpenAI list response has a `data` array");
    assert_eq!(data.len(), 1, "exactly one orchestrated model is exposed");
    assert_eq!(data[0]["id"], "fugufork");
    assert_eq!(data[0]["object"], "model");
    assert!(data[0]["created"].is_number());
}

/// Regression guard for the privacy intent stated in `list_models`: the
/// upstream providers behind the router must never leak through this endpoint.
#[tokio::test]
async fn models_endpoint_does_not_disclose_upstream_providers() {
    let response = test_app(None)
        .oneshot(get("/v1/models"))
        .await
        .expect("request completes");
    let body = body_json(response).await.to_string();

    for id in worker_ids() {
        assert!(
            !body.contains(&id.0),
            "worker id {} leaked through /v1/models: {body}",
            id.0
        );
    }
}

#[tokio::test]
async fn unknown_route_is_not_found() {
    let response = test_app(None)
        .oneshot(get("/v1/definitely-not-a-route"))
        .await
        .expect("request completes");
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn chat_completions_rejects_get() {
    let response = test_app(None)
        .oneshot(get("/v1/chat/completions"))
        .await
        .expect("request completes");
    assert_eq!(response.status(), StatusCode::METHOD_NOT_ALLOWED);
}

// ------------------------------------------------------------ chat completions

#[tokio::test]
async fn chat_completion_returns_an_openai_shaped_response() {
    let response = test_app(None)
        .oneshot(post_json("/v1/chat/completions", &chat_payload()))
        .await
        .expect("request completes");
    assert_eq!(response.status(), StatusCode::OK);

    let body = body_json(response).await;
    assert_eq!(body["object"], "chat.completion");
    assert!(body["id"].is_string(), "response carries an id");
    assert!(body["created"].is_number(), "response carries a timestamp");

    let choice = &body["choices"][0];
    assert_eq!(choice["index"], 0);
    assert_eq!(choice["message"]["role"], "assistant");
    assert!(
        !choice["message"]["content"]
            .as_str()
            .unwrap_or_default()
            .is_empty(),
        "assistant content should not be empty"
    );
    assert!(
        choice["finish_reason"].is_string(),
        "finish_reason is populated"
    );
}

#[tokio::test]
async fn per_step_coordinator_is_selectable_over_http() {
    let mut payload = chat_payload();
    payload["coordinator"] = json!("perstep");

    let response = test_app(None)
        .oneshot(post_json("/v1/chat/completions", &payload))
        .await
        .expect("request completes");

    assert_eq!(response.status(), StatusCode::OK);
    let body = body_json(response).await;
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["choices"][0]["message"]["role"], "assistant");
}

#[tokio::test]
async fn agent_mask_restricting_the_pool_is_accepted() {
    let mut payload = chat_payload();
    payload["coordinator"] = json!("perstep");
    // k-of-n: only the first worker is available.
    payload["agent_mask"] = json!([true, false, false]);

    let response = test_app(None)
        .oneshot(post_json("/v1/chat/completions", &payload))
        .await
        .expect("request completes");

    assert_eq!(response.status(), StatusCode::OK);
    let body = body_json(response).await;
    assert_eq!(body["object"], "chat.completion");
}

#[tokio::test]
async fn agent_mask_of_the_wrong_length_is_rejected() {
    let mut payload = chat_payload();
    payload["coordinator"] = json!("perstep");
    // The pool has three workers; a two-slot mask is ambiguous.
    payload["agent_mask"] = json!([true, false]);

    let response = test_app(None)
        .oneshot(post_json("/v1/chat/completions", &payload))
        .await
        .expect("request completes");

    assert!(
        response.status().is_client_error() || response.status().is_server_error(),
        "a mismatched agent_mask must not be silently ignored (got {})",
        response.status()
    );
}

#[tokio::test]
async fn malformed_json_is_rejected() {
    let request = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from("{ this is not json "))
        .expect("valid request");

    let response = test_app(None)
        .oneshot(request)
        .await
        .expect("request completes");
    assert!(
        response.status().is_client_error(),
        "malformed JSON should be a 4xx, got {}",
        response.status()
    );
}

#[tokio::test]
async fn missing_messages_field_is_rejected() {
    let response = test_app(None)
        .oneshot(post_json(
            "/v1/chat/completions",
            &json!({ "model": "fugu" }),
        ))
        .await
        .expect("request completes");
    assert!(
        response.status().is_client_error(),
        "a request without `messages` should be a 4xx, got {}",
        response.status()
    );
}

// --------------------------------------------------------------------- auth

#[tokio::test]
async fn configured_bearer_token_is_required() {
    let var = "FUGUFORK_TEST_KEY_REQUIRED";
    std::env::set_var(var, "s3cret");

    let response = test_app(Some(var))
        .oneshot(post_json("/v1/chat/completions", &chat_payload()))
        .await
        .expect("request completes");

    assert_eq!(
        response.status(),
        StatusCode::UNAUTHORIZED,
        "requests without a bearer token must be rejected when a key is configured"
    );
}

#[tokio::test]
async fn correct_bearer_token_is_accepted() {
    let var = "FUGUFORK_TEST_KEY_ACCEPTED";
    std::env::set_var(var, "s3cret");

    let request = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::AUTHORIZATION, "Bearer s3cret")
        .body(Body::from(chat_payload().to_string()))
        .expect("valid request");

    let response = test_app(Some(var))
        .oneshot(request)
        .await
        .expect("request completes");
    assert_eq!(response.status(), StatusCode::OK);
}

#[tokio::test]
async fn wrong_bearer_token_is_rejected() {
    let var = "FUGUFORK_TEST_KEY_WRONG";
    std::env::set_var(var, "s3cret");

    let request = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::AUTHORIZATION, "Bearer not-the-key")
        .body(Body::from(chat_payload().to_string()))
        .expect("valid request");

    let response = test_app(Some(var))
        .oneshot(request)
        .await
        .expect("request completes");
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn health_stays_public_even_when_auth_is_configured() {
    let var = "FUGUFORK_TEST_KEY_HEALTH";
    std::env::set_var(var, "s3cret");

    let response = test_app(Some(var))
        .oneshot(get("/health"))
        .await
        .expect("request completes");
    assert_eq!(
        response.status(),
        StatusCode::OK,
        "/health must remain reachable for liveness probes"
    );
}

#[tokio::test]
async fn missing_api_key_environment_variable_is_a_config_error() {
    let ids = worker_ids();
    let workers = WorkerPool::from_ids(ids.clone());
    let router = TrinityRouter::load_with_worker_ids(&router_config(), ids).expect("router loads");
    let conductor = Conductor::new(router, workers, ConductorConfig::default());

    let config = ServerConfig {
        api_key_env: Some("FUGUFORK_TEST_KEY_THAT_IS_NEVER_SET".to_string()),
        ..ServerConfig::default()
    };

    assert!(
        create_app_with_config(Arc::new(conductor), &config).is_err(),
        "naming a missing env var must fail loudly instead of silently disabling auth"
    );
}
