// OpenFugu — Apache-2.0. Offline mock worker pools (Phase 0).
//
// These let the whole TRINITY loop and the Conductor DAG executor run with no
// API keys and no model weights, exactly like the Python MockWorker classes in
// openfugu/mini.py and openfugu/ultra.py. Api/Local backends (reqwest / candle)
// arrive in Phase 1+.

#[cfg(feature = "api")]
use std::time::{Duration, Instant};

use fugu_core::{truncate_chars, Message, Worker, DEFAULT_SLOT_LABELS};

/// TRINITY-line offline stand-in (mirrors openfugu/mini.py `MockWorker`).
///
/// Deterministic, so the full loop runs with no keys. The verifier accepts on
/// the 2nd verification, demonstrating that the loop terminates via ACCEPT
/// rather than only by max-turns. `hint` is the role name.
#[derive(Default)]
pub struct MockWorker {
    verifications: u32,
}

impl MockWorker {
    pub fn new() -> Self {
        MockWorker::default()
    }
}

impl Worker for MockWorker {
    fn call(&mut self, hint: &str, _messages: &[Message], agent_id: usize) -> Result<String, String> {
        let slot = DEFAULT_SLOT_LABELS
            .get(agent_id)
            .copied()
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("agent{agent_id}"));
        Ok(match hint {
            "Thinker" => "Analysis: decompose, solve, then verify.\n\
                 <suggestion>break the task into steps and check the result</suggestion>\n\
                 <suggested_role>solver</suggested_role>"
                .to_string(),
            "Verifier" => {
                self.verifications += 1;
                if self.verifications >= 2 {
                    "ACCEPT — solution is complete.".to_string()
                } else {
                    "REJECT — tighten the final step.".to_string()
                }
            }
            _ => format!("[{slot}] concrete work toward the solution."),
        })
    }
}

/// Conductor-line offline stand-in (mirrors openfugu/ultra.py `MockWorker`).
/// `hint` is the subtask string; reply echoes it so the parser + DAG executor
/// can be tested with no keys.
#[derive(Default)]
pub struct UltraMockWorker;

impl UltraMockWorker {
    pub fn new() -> Self {
        UltraMockWorker
    }
}

impl Worker for UltraMockWorker {
    fn call(&mut self, hint: &str, _messages: &[Message], agent_id: usize) -> Result<String, String> {
        Ok(format!("[agent {agent_id}] result for: {}", truncate_chars(hint, 50)))
    }
}

/// One worker slot: its own model id, OpenAI-compatible base URL, and key. This
/// makes the pool genuinely HETEROGENEOUS across providers (each slot can be a
/// different vendor) — closer to litellm's universal layer than a single shared
/// endpoint.
#[cfg(feature = "api")]
#[derive(Clone)]
pub struct Slot {
    pub model: String,
    /// e.g. `https://api.openai.com/v1` — `/chat/completions` is appended.
    pub api_base: String,
    pub api_key: Option<String>,
}

// Manual Debug so an accidental `{:?}` never prints the secret.
#[cfg(feature = "api")]
impl std::fmt::Debug for Slot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Slot")
            .field("model", &self.model)
            .field("api_base", &self.api_base)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .finish()
    }
}

#[cfg(feature = "api")]
impl Slot {
    pub fn new(model: impl Into<String>, api_base: impl Into<String>, api_key: Option<String>) -> Self {
        Slot {
            model: model.into(),
            api_base: api_base.into().trim_end_matches('/').to_string(),
            api_key,
        }
    }
}

/// Real worker pool over OpenAI-compatible `/chat/completions` endpoints — one
/// [`Slot`] (model + base + key) per agent slot, dispatched by `agent_id % len`.
/// Each slot may point at a different provider, so a single pool can mix OpenAI /
/// DeepSeek / a local vLLM / … each with its own credentials.
#[cfg(feature = "api")]
#[derive(Clone)]
pub struct ApiWorker {
    client: reqwest::blocking::Client,
    slots: Vec<Slot>,
    max_tokens: u32,
    temperature: f32,
    /// Extra attempts on TRANSIENT upstream failures (timeout/connect/5xx) before
    /// giving up. `2` => up to 3 tries total. A real gateway returns sporadic 500s
    /// (observed), so one hiccup must not fail the user's request.
    max_retries: u32,
    /// Per-call timeout budget — ALSO the retry budget: once cumulative time in a
    /// single `call` reaches this, we stop retrying. Bounds the worst-case time an
    /// orphaned (post-deadline) blocking task can run to ~one budget, not
    /// `retries × budget`.
    timeout: Duration,
}

#[cfg(feature = "api")]
impl ApiWorker {
    /// Errors if `slots` is empty (otherwise `agent_id % len` panics).
    /// `timeout_secs` is the per-request total timeout (reasoning models may need
    /// a large value).
    pub fn new(slots: Vec<Slot>, timeout_secs: u64) -> Result<Self, String> {
        if slots.is_empty() {
            return Err("ApiWorker needs at least one slot".to_string());
        }
        let timeout = std::time::Duration::from_secs(timeout_secs);
        let client = reqwest::blocking::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(10))
            .timeout(timeout)
            .build()
            .map_err(|e| e.to_string())?;
        Ok(ApiWorker { client, slots, max_tokens: 1024, temperature: 0.2, max_retries: 2, timeout })
    }

    /// Override the transient-failure retry budget (default 2 extra attempts).
    pub fn with_max_retries(mut self, n: u32) -> Self {
        self.max_retries = n;
        self
    }

    /// Slot summary WITHOUT keys (for logging).
    pub fn summary(&self) -> Vec<String> {
        self.slots.iter().map(|s| format!("{}@{}", s.model, s.api_base)).collect()
    }
}

/// Redact a reqwest error to a category — never the URL/headers (which can carry
/// the base host or credentials and would otherwise reach the client via 502).
#[cfg(feature = "api")]
fn redact_reqwest_error(e: &reqwest::Error) -> String {
    if let Some(s) = e.status() {
        format!("upstream returned HTTP {}", s.as_u16())
    } else if e.is_timeout() {
        "upstream request timed out".to_string()
    } else if e.is_connect() {
        "upstream connection failed".to_string()
    } else if e.is_decode() {
        "upstream response could not be decoded".to_string()
    } else {
        "upstream request failed".to_string()
    }
}

/// Transient = worth retrying: timeouts, connection failures, and 5xx (a flaky
/// gateway). 4xx (auth/bad request) and decode errors are NOT retried — retrying
/// them just wastes the client's time and the upstream's budget.
#[cfg(feature = "api")]
fn is_transient(e: &reqwest::Error) -> bool {
    if e.is_timeout() || e.is_connect() {
        return true;
    }
    e.status().map(|s| s.is_server_error()).unwrap_or(false)
}

#[cfg(feature = "api")]
impl Worker for ApiWorker {
    fn call(&mut self, _hint: &str, messages: &[Message], agent_id: usize) -> Result<String, String> {
        let slot = &self.slots[agent_id % self.slots.len()];
        let body = serde_json::json!({
            "model": slot.model,
            "messages": messages.iter().map(|m| serde_json::json!({
                "role": m.role, "content": m.content
            })).collect::<Vec<_>>(),
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        });
        let url = format!("{}/chat/completions", slot.api_base);
        // up to (1 + max_retries) attempts; retry only TRANSIENT failures, with
        // exponential backoff (200ms, 400ms, …). Each attempt rebuilds the request
        // (RequestBuilder is consumed by send) and is bounded by the client timeout.
        //
        // IDEMPOTENCY: this is a POST chat-completion. Retrying a 5xx can duplicate
        // upstream work/billing if the provider actually processed it. We accept
        // that (standard for LLM clients, and the motivating failure — a flaky
        // gateway 500 — is exactly what must be retried), but bound it two ways:
        // `max_retries`, and a cumulative time budget so retries never push a
        // single call (hence an orphaned post-deadline task) past ~one timeout.
        let call_start = Instant::now();
        let mut attempt = 0u32;
        loop {
            let mut req = self.client.post(&url).json(&body);
            if let Some(key) = &slot.api_key {
                req = req.bearer_auth(key);
            }
            match req
                .send()
                .and_then(|r| r.error_for_status())
                .and_then(|r| r.json::<serde_json::Value>())
            {
                // missing content => treat as failure, not a fake-empty success
                Ok(v) => {
                    return match v["choices"][0]["message"]["content"].as_str() {
                        Some(c) => Ok(c.to_string()),
                        None => {
                            Err("upstream response missing choices[0].message.content".to_string())
                        }
                    }
                }
                Err(e) => {
                    // retry only if transient, within the attempt budget, AND still
                    // inside the cumulative time budget (so an orphaned task can't
                    // run retries × timeout past the run deadline).
                    if is_transient(&e) && attempt < self.max_retries && call_start.elapsed() < self.timeout {
                        // backoff 200ms * 2^attempt (blocking client => blocking sleep)
                        let backoff = Duration::from_millis(200u64 << attempt);
                        std::thread::sleep(backoff);
                        attempt += 1;
                        continue;
                    }
                    // give up: abort the run; the server turns this into a 502. The
                    // error is REDACTED — never the URL/headers (base/key bearing).
                    return Err(redact_reqwest_error(&e));
                }
            }
        }
    }
}

// ---- UserAgent provider: a local OpenAI-compatible aggregator gateway --------
// The UserAgent Node exposes 100+ models behind ONE OpenAI-compatible endpoint,
// so it reuses `ApiWorker` wholesale — this is just the config/normalization/
// discovery layer on top. One base + one key; pick models by alias.

/// Normalize a UserAgent base URL so `{base}/chat/completions` is always correct:
/// ensure exactly one trailing `/v1` (handles both `…:58700` and `…:58700/v1`,
/// never `…/v1/v1`).
#[cfg(feature = "api")]
pub fn normalize_useragent_base(url: &str) -> String {
    let u = url.trim().trim_end_matches('/');
    if u.ends_with("/v1") {
        u.to_string()
    } else {
        format!("{u}/v1")
    }
}

/// Map a project model name to the alias the gateway expects: `useragent:auto`
/// -> `auto`, `useragent:qwen3-7-plus` -> `qwen3-7-plus`, plain names unchanged.
#[cfg(feature = "api")]
pub fn map_useragent_model(name: &str) -> &str {
    name.strip_prefix("useragent:").unwrap_or(name)
}

/// Accumulate an SSE stream's `choices[].delta.content` into the full reply.
/// Ignores blank lines, stops at `[DONE]`, and drops `reasoning_content` / tool /
/// metadata fields (only user-facing content).
#[cfg(feature = "api")]
pub fn parse_sse_content(body: &str) -> String {
    let mut out = String::new();
    for line in body.lines() {
        let line = line.trim();
        if let Some(data) = line.strip_prefix("data:") {
            let data = data.trim();
            if data == "[DONE]" {
                break;
            }
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(data) {
                if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
                    out.push_str(c);
                }
            }
        }
    }
    out
}

#[cfg(feature = "api")]
fn useragent_status_hint(code: u16) -> String {
    match code {
        401 => "401 — USERAGENT_API_KEY does not match the UserAgent Node's API_KEYS".to_string(),
        404 => "404 — base URL wrong (double `/v1`? check USERAGENT_BASE_URL)".to_string(),
        c => format!("UserAgent Node returned HTTP {c}"),
    }
}

/// Configuration for the local UserAgent aggregator gateway.
#[cfg(feature = "api")]
#[derive(Clone, Debug)]
pub struct UserAgentConfig {
    /// normalized, ends with `/v1`
    pub base: String,
    pub api_key: Option<String>,
    /// default model alias when none is given per-slot (`auto` lets the gateway pick)
    pub model: String,
    pub timeout_secs: u64,
}

#[cfg(feature = "api")]
impl UserAgentConfig {
    /// Resolve from env with the documented defaults (no key is hard-coded; the
    /// dev token `sk-useragent-local` must be set explicitly via USERAGENT_API_KEY).
    pub fn from_env() -> Self {
        let base = std::env::var("USERAGENT_BASE_URL")
            .unwrap_or_else(|_| "http://127.0.0.1:58700/v1".to_string());
        let api_key = std::env::var("USERAGENT_API_KEY").ok().filter(|s| !s.is_empty());
        let model = std::env::var("USERAGENT_MODEL").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| "auto".to_string());
        let timeout_secs = std::env::var("USERAGENT_TIMEOUT_MS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .map(|ms| (ms / 1000).max(1))
            .unwrap_or(120);
        UserAgentConfig { base: normalize_useragent_base(&base), api_key, model, timeout_secs }
    }

    pub fn models_url(&self) -> String {
        format!("{}/models", self.base)
    }

    /// Build a worker pool over the gateway: one slot per alias (or the default
    /// model if none given), all sharing the base + key. Reuses `ApiWorker`.
    /// NOTE: build off the async runtime (reqwest::blocking) — e.g. spawn_blocking.
    pub fn pool(&self, aliases: &[String]) -> Result<ApiWorker, String> {
        let models: Vec<String> = if aliases.is_empty() {
            vec![self.model.clone()]
        } else {
            aliases.iter().map(|a| a.trim().to_string()).filter(|a| !a.is_empty()).collect()
        };
        let slots = models
            .iter()
            .map(|m| Slot::new(map_useragent_model(m), self.base.clone(), self.api_key.clone()))
            .collect();
        ApiWorker::new(slots, self.timeout_secs)
    }

    /// `GET {base}/models` -> model ids (don't hard-code the catalogue). Run off
    /// the async runtime. Friendly hints for the common failures.
    pub fn list_models(&self) -> Result<Vec<String>, String> {
        let client = reqwest::blocking::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(10))
            .timeout(std::time::Duration::from_secs(15))
            .build()
            .map_err(|e| e.to_string())?;
        let mut req = client.get(self.models_url());
        if let Some(k) = &self.api_key {
            req = req.bearer_auth(k);
        }
        let resp = req.send().map_err(|e| {
            if e.is_connect() {
                format!("cannot reach UserAgent Node at {} — is it started? (`axum_server` on that port)", self.base)
            } else {
                redact_reqwest_error(&e)
            }
        })?;
        let status = resp.status();
        if !status.is_success() {
            return Err(useragent_status_hint(status.as_u16()));
        }
        let v: serde_json::Value = resp.json().map_err(|e| e.to_string())?;
        Ok(v["data"]
            .as_array()
            .map(|a| a.iter().filter_map(|m| m["id"].as_str().map(String::from)).collect())
            .unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifier_accepts_on_second_call() {
        let mut w = MockWorker::new();
        assert!(w.call("Verifier", &[], 0).unwrap().starts_with("REJECT"));
        assert!(w.call("Verifier", &[], 0).unwrap().starts_with("ACCEPT"));
    }

    #[test]
    fn worker_reply_uses_slot_label() {
        let mut w = MockWorker::new();
        assert!(w.call("Worker", &[], 0).unwrap().contains("gpt-5"));
    }

    #[test]
    fn ultra_mock_echoes_subtask() {
        let mut w = UltraMockWorker::new();
        assert_eq!(
            w.call("do a thing", &[], 3).unwrap(),
            "[agent 3] result for: do a thing"
        );
    }

    #[cfg(feature = "api")]
    #[test]
    fn retries_transient_5xx_then_succeeds() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        // a throwaway local server that returns 503, 503, then 200 (valid JSON):
        // proves the worker retries transient upstream failures rather than aborting.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let replies = [
                ("503 Service Unavailable", "{}"),
                ("503 Service Unavailable", "{}"),
                ("200 OK", r#"{"choices":[{"message":{"content":"recovered"}}]}"#),
            ];
            for (status, body) in replies {
                let (mut sock, _) = listener.accept().unwrap();
                let mut buf = [0u8; 2048];
                let _ = sock.read(&mut buf);
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes());
            }
        });
        let slot = Slot::new("m", format!("http://127.0.0.1:{port}"), None);
        let mut w = ApiWorker::new(vec![slot], 5).unwrap();
        let out = w.call("worker", &[Message::user("q")], 0).unwrap();
        assert_eq!(out, "recovered"); // 3rd attempt succeeded
        server.join().unwrap();
    }

    #[cfg(feature = "api")]
    #[test]
    fn does_not_retry_4xx() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        // 400 is a client error (non-transient) -> exactly ONE attempt, then fail.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf);
            let body = "{}";
            let resp = format!(
                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = sock.write_all(resp.as_bytes());
            // a SECOND accept would only return if the worker (wrongly) retried;
            // we assert single-attempt by the call failing while server thread ends.
        });
        let slot = Slot::new("m", format!("http://127.0.0.1:{port}"), None);
        let mut w = ApiWorker::new(vec![slot], 5).unwrap();
        let err = w.call("worker", &[Message::user("q")], 0).unwrap_err();
        assert!(err.contains("HTTP 400"), "got: {err}");
        server.join().unwrap();
    }

    #[cfg(feature = "api")]
    #[test]
    fn api_worker_parses_openai_response() {
        // a one-shot stdlib TCP server returning a canned OpenAI completion,
        // so ApiWorker's request build + parse is exercised with no real network.
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf);
            let body = r#"{"choices":[{"message":{"role":"assistant","content":"hello from pool"}}]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).unwrap();
        });

        let mut w = ApiWorker::new(
            vec![Slot::new(
                "test-model",
                format!("http://127.0.0.1:{port}/v1"),
                Some("sk-test".to_string()),
            )],
            120,
        )
        .unwrap();
        let reply = w.call("Worker", &[Message::user("hi")], 0).unwrap();
        assert_eq!(reply, "hello from pool");
        handle.join().unwrap();
    }

    #[cfg(feature = "api")]
    #[test]
    fn api_worker_rejects_empty_slots() {
        assert!(ApiWorker::new(vec![], 120).is_err());
    }

    #[cfg(feature = "api")]
    #[test]
    fn useragent_base_normalization() {
        assert_eq!(normalize_useragent_base("http://127.0.0.1:58700/v1"), "http://127.0.0.1:58700/v1");
        assert_eq!(normalize_useragent_base("http://127.0.0.1:58700"), "http://127.0.0.1:58700/v1");
        assert_eq!(normalize_useragent_base("http://127.0.0.1:58700/v1/"), "http://127.0.0.1:58700/v1");
        // never doubles /v1
        assert!(!format!("{}/chat/completions", normalize_useragent_base("http://x:58700")).contains("/v1/v1"));
    }

    #[cfg(feature = "api")]
    #[test]
    fn useragent_model_mapping() {
        assert_eq!(map_useragent_model("useragent:auto"), "auto");
        assert_eq!(map_useragent_model("useragent:qwen3-7-plus"), "qwen3-7-plus");
        assert_eq!(map_useragent_model("deepseek-v4-pro"), "deepseek-v4-pro");
    }

    #[cfg(feature = "api")]
    #[test]
    fn sse_accumulates_only_delta_content() {
        let sse = "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think\"}}]}\n\
                   \n\
                   data: {\"choices\":[{\"delta\":{\"content\":\"useragent\"}}]}\n\
                   data: {\"choices\":[{\"delta\":{\"content\":\"-ok\"}}]}\n\
                   data: [DONE]\n\
                   data: {\"choices\":[{\"delta\":{\"content\":\"ignored\"}}]}";
        assert_eq!(parse_sse_content(sse), "useragent-ok"); // reasoning dropped, stops at [DONE]
    }

    #[cfg(feature = "api")]
    #[test]
    fn useragent_list_models_and_chat_via_mock() {
        use std::io::{Read, Write};
        // a tiny gateway: /v1/models then a chat completion
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            for _ in 0..2 {
                let (mut s, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let _ = s.read(&mut buf);
                let req = String::from_utf8_lossy(&buf);
                let body = if req.contains("/models") {
                    r#"{"object":"list","data":[{"id":"deepseek-v4-pro"},{"id":"qwen3.7-max"}]}"#.to_string()
                } else {
                    r#"{"choices":[{"message":{"role":"assistant","content":"useragent-ok"}}]}"#.to_string()
                };
                let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}", body.len(), body);
                s.write_all(resp.as_bytes()).unwrap();
            }
        });
        let cfg = UserAgentConfig {
            base: normalize_useragent_base(&format!("http://127.0.0.1:{port}")),
            api_key: Some("sk-useragent-local".into()),
            model: "auto".into(),
            timeout_secs: 30,
        };
        assert_eq!(cfg.list_models().unwrap(), vec!["deepseek-v4-pro", "qwen3.7-max"]);
        let mut w = cfg.pool(&["deepseek-v4-pro".into()]).unwrap();
        assert_eq!(w.call("", &[Message::user("hi")], 0).unwrap(), "useragent-ok");
        handle.join().unwrap();
    }

    #[cfg(feature = "api")]
    #[test]
    fn slot_debug_redacts_key() {
        let s = Slot::new("m", "http://x/v1", Some("sk-secret".to_string()));
        let dbg = format!("{s:?}");
        assert!(dbg.contains("<redacted>"), "{dbg}");
        assert!(!dbg.contains("sk-secret"), "key leaked: {dbg}");
    }

    #[cfg(feature = "api")]
    #[test]
    fn slot_trims_trailing_slash() {
        let s = Slot::new("m", "http://x/v1/", None);
        assert_eq!(s.api_base, "http://x/v1");
    }
}
