// OpenFugu — Apache-2.0. Fugu as one OpenAI-compatible model endpoint.
//
// A client POSTs /v1/chat/completions as if calling one model; internally the
// TRINITY coordination loop routes each turn to a worker from a hidden pool and
// runs step_trinity until a verifier accepts. Mirrors openfugu/serve.py, but on
// axum/tokio instead of stdlib http.server.
//
// Concurrency: each request builds FRESH router + worker instances inside a
// spawn_blocking task, so requests run in parallel with no shared mutable state
// and no global lock — addressing the "single inference actor serializes
// everything" risk. (When Phase 2 brings an expensive GPU-resident router that
// cannot be rebuilt per request, that router moves behind a dedicated actor +
// queue; the worker pool stays per-request as here.)

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::{
    extract::{DefaultBodyLimit, Request, State},
    http::{header::AUTHORIZATION, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router as AxumRouter,
};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::Semaphore;

use fugu_conductor::{run_ultra_with_deadline, ConductorFormat};
use fugu_core::{Message, Role, RouteDecision, Router, Worker, RUN_DEADLINE_MSG};
use fugu_coordinator::{run_coordination, CoordConfig};

/// Cap on inbound request body size (defense against memory blowup). 1 MiB is far
/// above any real chat payload; oversized requests get 413.
const MAX_BODY_BYTES: usize = 1 << 20;

type MakeRouter = Box<dyn Fn() -> Box<dyn Router + Send> + Send + Sync>;
type MakeWorker = Box<dyn Fn() -> Box<dyn Worker + Send> + Send + Sync>;

/// Which orchestration engine a request runs through.
pub enum Engine {
    /// Fugu (TRINITY): per-turn router picks a worker; `step_trinity` loop.
    Trinity(MakeRouter),
    /// Fugu-Ultra (Conductor): a conductor LLM emits a workflow DAG, executed
    /// over the pool. `slot_labels` are listed to the conductor in its prompt;
    /// `format` picks the prompt style (3-list vs ToolScale for the official 3B).
    Ultra { make_conductor: MakeWorker, slot_labels: Vec<String>, format: ConductorFormat },
}

/// Builds engine/worker afresh per request (cheap handles for resident models).
pub struct AppState {
    pub engine: Engine,
    pub make_worker: MakeWorker,
    pub cfg: CoordConfig,
    pub model_name: String,
    /// Bounds in-flight runs (each holds a blocking thread). Excess requests get
    /// 429 instead of silently exhausting the blocking pool.
    pub run_limit: Arc<Semaphore>,
    /// Wall-clock cap per run (a stalled upstream can't pin a slot forever).
    pub run_timeout: Duration,
    /// Required inbound bearer token for `/v1/*`. `None` = auth DISABLED (dev only;
    /// the server logs a loud warning at boot). Set via FUGU_SERVE_API_KEY.
    pub auth_token: Option<String>,
}

impl AppState {
    /// Construct with sensible server defaults (`max_inflight` concurrent runs,
    /// `timeout_secs` per run).
    pub fn new(
        engine: Engine,
        make_worker: MakeWorker,
        cfg: CoordConfig,
        model_name: String,
        max_inflight: usize,
        timeout_secs: u64,
    ) -> Self {
        AppState {
            engine,
            make_worker,
            cfg,
            model_name,
            run_limit: Arc::new(Semaphore::new(max_inflight)),
            run_timeout: Duration::from_secs(timeout_secs),
            auth_token: None,
        }
    }

    /// Set the required inbound bearer token (`None` leaves auth disabled).
    pub fn with_auth(mut self, token: Option<String>) -> Self {
        self.auth_token = token;
        self
    }

    fn engine_label(&self) -> &'static str {
        match self.engine {
            Engine::Trinity(_) => "trinity",
            Engine::Ultra { .. } => "ultra",
        }
    }
}

#[derive(Deserialize)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct ChatRequest {
    /// Accepted for OpenAI-client compatibility but INTENTIONALLY ignored: the
    /// served entity is the orchestrator, so the response always reports
    /// `state.model_name` (see `run_chat`). Echoing this back would misrepresent
    /// what actually ran. Kept as a field so deserialization doesn't reject it.
    #[serde(default)]
    #[allow(dead_code)]
    model: Option<String>,
    #[serde(default)]
    messages: Vec<ChatMessage>,
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn chat_response(text: &str, model: &str, turns: usize) -> Value {
    json!({
        "id": format!("chatcmpl-{}", uuid::Uuid::new_v4().simple()),
        "object": "chat.completion",
        "created": now_secs(),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop",
        }],
        // standard token fields (0 — the pool is hidden) so OpenAI clients that
        // read usage don't choke; fugu_turns surfaces orchestration depth.
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "fugu_turns": turns,
        },
    })
}

pub fn build_app(state: Arc<AppState>) -> AxumRouter {
    // `/v1/*` requires the inbound bearer token (when configured); health/readiness
    // probes stay open so orchestrators can poll them without a credential.
    let protected = AxumRouter::new()
        .route("/v1/chat/completions", post(chat_completions))
        // tolerate a trailing slash, like serve.py's `path.rstrip("/")`
        .route("/v1/chat/completions/", post(chat_completions))
        .route("/v1/models", get(list_models))
        .route_layer(middleware::from_fn_with_state(state.clone(), require_auth));
    AxumRouter::new()
        .merge(protected)
        .route("/health", get(health)) // liveness: process is up
        .route("/ready", get(ready)) // readiness: model loaded, safe for traffic
        .route("/", get(health))
        .fallback(not_found)
        // bound request body size before anything else touches it
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(state)
}

/// Inbound auth gate for `/v1/*`. Constant-comparison of the `Authorization:
/// Bearer <token>` header against the configured token; 401 on mismatch. When no
/// token is configured the gate is open (dev mode) — boot logs a warning.
async fn require_auth(State(state): State<Arc<AppState>>, req: Request, next: Next) -> Response {
    let Some(expected) = state.auth_token.as_deref() else {
        return next.run(req).await; // auth disabled
    };
    // RFC 7235: the auth SCHEME is case-insensitive ("Bearer"/"bearer"/"BEARER").
    let presented = req
        .headers()
        .get(AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|h| h.split_once(' '))
        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
        .map(|(_, tok)| tok.trim());
    let ok = presented.is_some_and(|t| constant_time_eq(t.as_bytes(), expected.as_bytes()));
    if ok {
        next.run(req).await
    } else {
        (StatusCode::UNAUTHORIZED, Json(json!({"error": "missing or invalid bearer token"})))
            .into_response()
    }
}

/// Length-checked, constant-time byte comparison (no early return on first
/// mismatch) so token verification doesn't leak content via timing. The length
/// check leaks only the token LENGTH, which is not secret.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

async fn not_found() -> impl IntoResponse {
    (StatusCode::NOT_FOUND, Json(json!({"error": "not found"})))
}

async fn health(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({"status": "ok", "model": state.model_name}))
}

/// Readiness: the model/pool is loaded before the server binds, so reaching this
/// handler means we are ready to serve. Kept distinct from `/health` so k8s can
/// use separate liveness vs readiness probes.
async fn ready(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({"status": "ready", "model": state.model_name}))
}

async fn list_models(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{"id": state.model_name, "object": "model", "owned_by": "openfugu"}],
    }))
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatRequest>,
) -> impl IntoResponse {
    // per-request id for log correlation (also returned as x-request-id)
    let req_id = uuid::Uuid::new_v4().simple().to_string();
    let started = Instant::now();
    let engine = state.engine_label();

    let (status, body, turns) = run_chat(&state, req).await;

    // one structured (key=value) log line per request — the operational signal
    // (status, latency, engine, depth, correlation id) without any payload/keys.
    eprintln!(
        "[serve] req_id={req_id} method=POST path=/v1/chat/completions status={} latency_ms={} engine={engine} turns={}",
        status.as_u16(),
        started.elapsed().as_millis(),
        turns.map(|t| t.to_string()).unwrap_or_else(|| "-".into()),
    );
    ([("x-request-id", req_id)], (status, Json(body)))
}

/// The orchestration run, isolated so the handler has a single logging exit.
/// Returns (status, json body, orchestration depth if the run produced one).
async fn run_chat(state: &Arc<AppState>, req: ChatRequest) -> (StatusCode, Value, Option<usize>) {
    if req.messages.is_empty() {
        return (StatusCode::BAD_REQUEST, json!({"error": "messages required"}), None);
    }
    // the user query = last user message (faithful to serve.py)
    let query = req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content.clone())
        .unwrap_or_default();
    // HONEST identity: report the model that actually served (the orchestrator),
    // NOT the client's requested `model` string — echoing that would mislead
    // monitoring/billing about what really ran (the request `model` is ignored).
    let resp_model = state.model_name.clone();

    // backpressure: refuse rather than exhaust the blocking pool
    let permit = match state.run_limit.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            return (
                StatusCode::TOO_MANY_REQUESTS,
                json!({"error": "too many in-flight fugu runs"}),
                None,
            )
        }
    };

    let timeout = state.run_timeout;
    // hard deadline handed INTO the blocking run so it self-terminates near the
    // cap (instead of orphaning and pinning `permit` past the client's timeout).
    let deadline = Instant::now() + timeout;
    let state = state.clone();
    let join = tokio::task::spawn_blocking(move || -> Result<(String, usize), String> {
        let _permit = permit; // released when the run actually ends
        let mut worker = (state.make_worker)();
        match &state.engine {
            Engine::Trinity(make_router) => {
                let mut router = make_router();
                let mut cfg = state.cfg.clone();
                cfg.deadline = Some(deadline);
                let res = run_coordination(router.as_mut(), worker.as_mut(), &cfg, &query)?;
                Ok((res.final_answer, res.turns.len()))
            }
            Engine::Ultra { make_conductor, slot_labels, format } => {
                let mut conductor = make_conductor();
                let res = run_ultra_with_deadline(
                    conductor.as_mut(), worker.as_mut(), &query, slot_labels, *format, Some(deadline),
                )
                // full detail (may include conductor-controlled text) to logs
                // only; the client gets a fixed, non-leaky category.
                .map_err(|e| {
                    eprintln!("[serve] ultra run failed: {e}");
                    e.redacted().to_string()
                })?;
                Ok((res.final_answer, res.steps.len()))
            }
        }
    });

    match tokio::time::timeout(timeout, join).await {
        Ok(Ok(Ok((answer, depth)))) => (
            StatusCode::OK,
            chat_response(&answer, &resp_model, depth),
            Some(depth),
        ),
        // a run that tripped its own deadline is a TIMEOUT (504), not a 502
        Ok(Ok(Err(e))) if e == RUN_DEADLINE_MSG => {
            (StatusCode::GATEWAY_TIMEOUT, json!({"error": "fugu run timed out"}), None)
        }
        // a worker/provider error aborts the run -> 502 (not a fake 200)
        Ok(Ok(Err(e))) => (StatusCode::BAD_GATEWAY, json!({"error": e}), None),
        // the blocking task panicked
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({"error": e.to_string()}),
            None,
        ),
        // exceeded the per-run wall-clock cap (the orphan stops at its next
        // deadline check, releasing the permit shortly after)
        Err(_) => (StatusCode::GATEWAY_TIMEOUT, json!({"error": "fugu run timed out"}), None),
    }
}

/// Parse `--slot-models` into per-slot `Slot{model, base, key}`. Each entry is
/// `model[@base][@ENV_KEY]`; the key is referenced by ENV VAR NAME (never the
/// literal secret), so credentials don't appear in argv.
///
/// A `@` segment that is WRITTEN but empty (`model@@KEY`, `model@base@`) is a
/// hard error — it must not silently fall back to the default key (that could
/// send one provider's key to another). Omitting `@base`/`@ENV_KEY` entirely
/// falls back to `default_base`/`default_key`. A named-but-unset env var errors.
/// (Base URLs must not contain `@`/userinfo — put auth in the env key.)
pub fn parse_slots(
    csv: &str,
    default_base: &str,
    default_key: &Option<String>,
) -> Result<Vec<fugu_workers::Slot>, String> {
    use fugu_workers::Slot;
    let mut slots = Vec::new();
    for entry in csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let parts: Vec<&str> = entry.split('@').map(str::trim).collect();
        if parts.len() > 3 {
            return Err(format!("bad slot `{entry}` — too many `@` (use model[@base][@ENV_KEY]; base must not contain `@`)"));
        }
        let model = parts[0];
        if model.is_empty() {
            return Err(format!("empty model in slot `{entry}`"));
        }
        // a present-but-empty segment is a typo, not a fallback
        if parts.len() >= 2 && parts[1].is_empty() {
            return Err(format!("empty base in slot `{entry}` (omit the `@` to use the default)"));
        }
        if parts.len() == 3 && parts[2].is_empty() {
            return Err(format!("empty env-key name in slot `{entry}` (omit the `@` to use the default)"));
        }
        let base = parts.get(1).map(|s| s.to_string()).unwrap_or_else(|| default_base.to_string());
        let key = match parts.get(2) {
            Some(env) => Some(
                std::env::var(env)
                    .map_err(|_| format!("slot `{model}` references env key `{env}`, which is unset"))?,
            ),
            None => default_key.clone(),
        };
        if key.is_none() && !(base.contains("localhost") || base.contains("127.0.0.1")) {
            eprintln!("[serve] WARNING: slot `{model}` @ {base} has no key — calls may 401");
        }
        slots.push(Slot::new(model, base, key));
    }
    if slots.is_empty() {
        return Err("--slot-models parsed to zero slots".to_string());
    }
    Ok(slots)
}

/// A cheap, cloneable handle to ONE expensive resident router (e.g. the candle
/// Qwen3 backbone, which must not be rebuilt per request). Each `route()` briefly
/// locks the shared model for a single forward; worker I/O between routes runs
/// outside the lock, so requests interleave. Resolves the Phase-2 "router can't
/// be a per-request factory" interface concern.
#[derive(Clone)]
pub struct SharedRouter(pub Arc<Mutex<Box<dyn Router + Send>>>);

impl SharedRouter {
    pub fn new(router: Box<dyn Router + Send>) -> Self {
        SharedRouter(Arc::new(Mutex::new(router)))
    }
}

impl Router for SharedRouter {
    fn route(&mut self, messages: &[Message], sample: bool, mask: Option<&[bool]>) -> Result<RouteDecision, String> {
        self.0
            .lock()
            .map_err(|e| format!("router lock poisoned: {e}"))?
            .route(messages, sample, mask)
    }
}

/// Phase 1 placeholder router (the trained Qwen3 router is Phase 2): alternates
/// Worker/Verifier so the loop runs and terminates offline.
pub struct MockRouter {
    turn: usize,
}

impl MockRouter {
    pub fn new() -> Self {
        MockRouter { turn: 0 }
    }
}

impl Default for MockRouter {
    fn default() -> Self {
        MockRouter::new()
    }
}

impl Router for MockRouter {
    fn route(&mut self, _messages: &[Message], _sample: bool, _mask: Option<&[bool]>) -> Result<RouteDecision, String> {
        let role = if self.turn.is_multiple_of(2) {
            Role::Worker
        } else {
            Role::Verifier
        };
        self.turn += 1;
        Ok(RouteDecision {
            agent_id: 0,
            role_id: role.id(),
            role_name: role,
            agent_logits: vec![],
            role_logits: vec![],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::{to_bytes, Body};
    use axum::http::Request;
    use fugu_workers::MockWorker;
    use tower::ServiceExt; // for `oneshot`

    fn mock_state() -> Arc<AppState> {
        Arc::new(AppState::new(
            Engine::Trinity(Box::new(|| Box::new(MockRouter::new()))),
            Box::new(|| Box::new(MockWorker::new())),
            CoordConfig::default(),
            "fugu".to_string(),
            8,
            30,
        ))
    }

    async fn post_json(app: AxumRouter, body: Value) -> (StatusCode, Value) {
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    #[tokio::test]
    async fn chat_completion_returns_openai_shape() {
        let app = build_app(mock_state());
        let (status, v) = post_json(
            app,
            json!({"messages": [{"role": "user", "content": "solve it"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(v["object"], "chat.completion");
        assert_eq!(v["choices"][0]["message"]["role"], "assistant");
        assert!(v["choices"][0]["message"]["content"].is_string());
        // mock loop terminates via verifier accept within a few turns
        assert!(v["usage"]["fugu_turns"].as_u64().unwrap() >= 1);
    }

    #[tokio::test]
    async fn ultra_engine_runs_workflow() {
        use fugu_conductor::CannedConductor;
        let state = Arc::new(AppState::new(
            Engine::Ultra {
                make_conductor: Box::new(|| Box::new(CannedConductor::default())),
                slot_labels: fugu_core::DEFAULT_SLOT_LABELS.iter().map(|s| s.to_string()).collect(),
                format: ConductorFormat::ThreeList,
            },
            Box::new(|| Box::new(fugu_workers::UltraMockWorker::new())),
            CoordConfig::default(),
            "fugu".to_string(),
            8,
            30,
        ));
        let (status, v) = post_json(
            build_app(state),
            json!({"messages": [{"role": "user", "content": "solve it"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(v["choices"][0]["message"]["content"].is_string());
        // canned DAG has 3 steps -> fugu_turns reports orchestration depth
        assert_eq!(v["usage"]["fugu_turns"].as_u64().unwrap(), 3);
    }

    #[tokio::test]
    async fn empty_messages_is_400() {
        let app = build_app(mock_state());
        let (status, v) = post_json(app, json!({"messages": []})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(v["error"].is_string());
    }

    #[test]
    fn parse_slots_fallback_and_overrides() {
        let def_key = Some("DEFAULT".to_string());
        // plain model -> default base + default key
        let s = parse_slots("gpt-4o-mini", "https://d/v1", &def_key).unwrap();
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].api_base, "https://d/v1");
        assert_eq!(s[0].api_key.as_deref(), Some("DEFAULT"));
        // own base, default key
        let s = parse_slots("m@http://localhost:11434/v1", "https://d/v1", &def_key).unwrap();
        assert_eq!(s[0].api_base, "http://localhost:11434/v1");
    }

    #[test]
    fn parse_slots_env_key_resolution() {
        std::env::set_var("FUGU_TEST_KEY_A", "sk-aaa");
        let s = parse_slots("m@https://x/v1@FUGU_TEST_KEY_A", "https://d/v1", &None).unwrap();
        assert_eq!(s[0].api_key.as_deref(), Some("sk-aaa"));
        // unset env var -> hard error
        assert!(parse_slots("m@https://x/v1@FUGU_TEST_KEY_UNSET_XYZ", "https://d/v1", &None).is_err());
    }

    #[test]
    fn parse_slots_rejects_empty_segments() {
        // empty base (written @@) must error, NOT fall back (could send wrong key)
        assert!(parse_slots("m@@KEY", "https://d/v1", &None).is_err());
        // empty trailing key must error
        assert!(parse_slots("m@https://x/v1@", "https://d/v1", &Some("D".into())).is_err());
        // empty model
        assert!(parse_slots("@https://x/v1", "https://d/v1", &None).is_err());
        // too many @ (e.g. userinfo URL) rejected
        assert!(parse_slots("m@https://u:p@host/v1@KEY", "https://d/v1", &None).is_err());
    }

    fn authed_state(token: &str) -> Arc<AppState> {
        Arc::new(
            AppState::new(
                Engine::Trinity(Box::new(|| Box::new(MockRouter::new()))),
                Box::new(|| Box::new(MockWorker::new())),
                CoordConfig::default(),
                "fugu".to_string(),
                8,
                30,
            )
            .with_auth(Some(token.to_string())),
        )
    }

    async fn get_with(app: AxumRouter, uri: &str, bearer: Option<&str>) -> StatusCode {
        let mut b = Request::builder().method("POST").uri(uri).header("content-type", "application/json");
        if let Some(t) = bearer {
            b = b.header("authorization", format!("Bearer {t}"));
        }
        let req = b
            .body(Body::from(json!({"messages":[{"role":"user","content":"x"}]}).to_string()))
            .unwrap();
        app.oneshot(req).await.unwrap().status()
    }

    #[tokio::test]
    async fn auth_required_when_token_set() {
        let app = build_app(authed_state("sk-secret"));
        // no token -> 401
        assert_eq!(get_with(app.clone(), "/v1/chat/completions", None).await, StatusCode::UNAUTHORIZED);
        // wrong token -> 401
        assert_eq!(get_with(app.clone(), "/v1/chat/completions", Some("nope")).await, StatusCode::UNAUTHORIZED);
        // right token -> 200
        assert_eq!(get_with(app, "/v1/chat/completions", Some("sk-secret")).await, StatusCode::OK);
    }

    #[tokio::test]
    async fn auth_scheme_is_case_insensitive() {
        // RFC 7235: scheme is case-insensitive — a BEARER/bearer prefix must work.
        let state = authed_state("sk-secret");
        let app = build_app(state);
        for uri in ["/v1/chat/completions"] {
            let req = Request::builder()
                .method("POST")
                .uri(uri)
                .header("content-type", "application/json")
                .header("authorization", "BEARER sk-secret")
                .body(Body::from(json!({"messages":[{"role":"user","content":"x"}]}).to_string()))
                .unwrap();
            assert_eq!(app.clone().oneshot(req).await.unwrap().status(), StatusCode::OK);
        }
    }

    #[test]
    fn constant_time_eq_basics() {
        assert!(constant_time_eq(b"abc", b"abc"));
        assert!(!constant_time_eq(b"abc", b"abd"));
        assert!(!constant_time_eq(b"abc", b"abcd")); // length mismatch
    }

    #[tokio::test]
    async fn health_and_ready_are_public_even_with_auth() {
        let app = build_app(authed_state("sk-secret"));
        for uri in ["/health", "/ready"] {
            let resp = app
                .clone()
                .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "{uri} must be public");
        }
    }

    #[tokio::test]
    async fn response_model_is_orchestrator_not_client_echo() {
        // client asks for "gpt-9-ultra"; the response must report the served model
        let app = build_app(mock_state());
        let (status, v) = post_json(
            app,
            json!({"model": "gpt-9-ultra", "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(v["model"], "fugu"); // NOT the client's "gpt-9-ultra"
    }

    #[tokio::test]
    async fn oversized_body_is_rejected() {
        let app = build_app(mock_state());
        let big = "a".repeat((MAX_BODY_BYTES + 1024).max(2 << 20));
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({"messages":[{"role":"user","content": big}]}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[tokio::test]
    async fn health_and_models_endpoints() {
        let app = build_app(mock_state());
        let resp = app
            .clone()
            .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let resp = app
            .oneshot(Request::builder().uri("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }
}
