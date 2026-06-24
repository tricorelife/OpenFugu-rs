// OpenFugu — Apache-2.0. `fugu-serve` binary: boot the OpenAI-compatible
// endpoint. Defaults to the offline mock pool (no keys); pass --slot-models to
// use a real OpenAI-compatible worker pool.
//
//   fugu-serve --port 8088
//   fugu-serve --port 8088 --slot-models "gpt-4o-mini,gpt-4o" \
//              --api-base https://api.openai.com/v1     # FUGU_API_KEY / OPENAI_API_KEY
//
// The router is the Phase 1 MockRouter (the trained Qwen3 router is Phase 2).

use std::error::Error;
use std::path::PathBuf;
use std::sync::Arc;

use fugu_backbone_candle::Qwen3Backbone;
use fugu_conductor::CannedConductor;
use fugu_coordinator::CoordConfig;
use fugu_core::{Router, DEFAULT_SLOT_LABELS};
use fugu_router::{load_router_head, FuguRouter};
use fugu_serve::{build_app, parse_slots, AppState, Engine, MockRouter, SharedRouter};
use fugu_workers::{ApiWorker, MockWorker, UserAgentConfig};

type MakeWorker = Box<dyn Fn() -> Box<dyn fugu_core::Worker + Send> + Send + Sync>;

fn arg(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1).cloned())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let port: u16 = arg(&args, "--port").and_then(|p| p.parse().ok()).unwrap_or(8088);
    let max_turns: usize = arg(&args, "--max-turns").and_then(|p| p.parse().ok()).unwrap_or(5);
    let max_inflight: usize = arg(&args, "--max-inflight").and_then(|p| p.parse().ok()).unwrap_or(32);
    let timeout_secs: u64 = arg(&args, "--timeout-secs").and_then(|p| p.parse().ok()).unwrap_or(180);
    let slot_models = arg(&args, "--slot-models");
    let api_base = arg(&args, "--api-base").unwrap_or_else(|| {
        std::env::var("FUGU_BASE_URL")
            .or_else(|_| std::env::var("OPENAI_BASE_URL"))
            .unwrap_or_else(|_| "https://api.openai.com/v1".to_string())
    });
    let api_key = std::env::var("FUGU_API_KEY")
        .or_else(|_| std::env::var("OPENAI_API_KEY"))
        .ok();

    let cfg = CoordConfig {
        max_turns,
        // deterministic argmax routing for serving: reproducible, and avoids a
        // shared resident router's rng_state being mutated across concurrent
        // requests (which sampled routing would do).
        sample: false,
        ..CoordConfig::default()
    };

    // per-call worker timeout, capped to the whole-run timeout (a single upstream
    // call shouldn't outlive the run the client is already waiting on).
    let wt: u64 = arg(&args, "--worker-timeout-secs")
        .and_then(|s| s.parse().ok())
        .unwrap_or(600)
        .min(timeout_secs);

    // worker pool: ONE of (a) the local UserAgent gateway (--useragent[-models]),
    // (b) an explicit OpenAI-compatible pool (--slot-models), or (c) the mock.
    // reqwest::blocking builds an internal runtime, so any ApiWorker is built on a
    // blocking thread (constructing it on the async runtime panics).
    let ua_models = arg(&args, "--useragent-models");
    let use_ua = ua_models.is_some() || args.iter().any(|a| a == "--useragent");

    let (make_worker, slot_labels): (MakeWorker, Vec<String>) = if use_ua {
        let cfg = UserAgentConfig::from_env();
        let aliases: Vec<String> = ua_models
            .map(|s| s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect())
            .unwrap_or_default();
        let labels = if aliases.is_empty() { vec![cfg.model.clone()] } else { aliases.clone() };
        let cfg2 = cfg.clone();
        let tmpl = tokio::task::spawn_blocking(move || cfg2.pool(&aliases))
            .await
            .map_err(|e| e.to_string())??;
        println!("[serve] worker pool: UserAgent gateway @ {} ({} slots): {:?}", cfg.base, tmpl.summary().len(), tmpl.summary());
        // best-effort connectivity check / catalogue (off the async runtime)
        match tokio::task::spawn_blocking(move || cfg.list_models()).await {
            Ok(Ok(ids)) => println!("[serve] UserAgent reachable — {} models available", ids.len()),
            Ok(Err(e)) => eprintln!("[serve] WARNING: UserAgent /v1/models failed: {e}"),
            Err(e) => eprintln!("[serve] WARNING: {e}"),
        }
        (Box::new(move || Box::new(tmpl.clone())), labels)
    } else if let Some(csv) = &slot_models {
        let slots = parse_slots(csv, &api_base, &api_key)?;
        let labels: Vec<String> = slots.iter().map(|s| s.model.clone()).collect();
        let tmpl = tokio::task::spawn_blocking(move || ApiWorker::new(slots, wt))
            .await
            .map_err(|e| e.to_string())??;
        println!("[serve] worker pool: API ({} slots): {:?}", tmpl.summary().len(), tmpl.summary());
        (Box::new(move || Box::new(tmpl.clone())), labels)
    } else {
        println!("[serve] worker pool: MOCK (no --slot-models / --useragent given)");
        (
            Box::new(|| Box::new(MockWorker::new())),
            DEFAULT_SLOT_LABELS.iter().map(|s| s.to_string()).collect(),
        )
    };

    let engine = if args.iter().any(|a| a == "--ultra") {
        // Fugu-Ultra: a conductor LLM emits the workflow DAG over the pool.
        let make_conductor: Box<dyn Fn() -> Box<dyn fugu_core::Worker + Send> + Send + Sync> =
            match arg(&args, "--conductor-model") {
                Some(spec) => {
                    let cslots = parse_slots(&spec, &api_base, &api_key)?;
                    // run_ultra always dispatches the conductor at slot 0; reject
                    // extra slots rather than silently ignoring them.
                    if cslots.len() != 1 {
                        return Err("--conductor-model must be exactly one model".into());
                    }
                    let c = tokio::task::spawn_blocking(move || ApiWorker::new(cslots, wt))
                        .await
                        .map_err(|e| e.to_string())??;
                    println!("[serve] conductor: API {:?}", c.summary());
                    Box::new(move || Box::new(c.clone()))
                }
                None => {
                    // CannedConductor returns a FIXED workflow for any query — fine
                    // offline, but a footgun with a real (paid) pool. Require an
                    // explicit opt-in there.
                    let allow_canned = args.iter().any(|a| a == "--allow-canned-conductor");
                    if slot_models.is_some() && !allow_canned {
                        return Err("--ultra with a real --slot-models needs --conductor-model \
                                    (or --allow-canned-conductor to force the fixed offline DAG)"
                            .into());
                    }
                    println!("[serve] conductor: CannedConductor (offline FIXED DAG, ignores the query)");
                    Box::new(|| Box::new(CannedConductor::default()))
                }
            };
        let format = match arg(&args, "--conductor-format") {
            Some(s) => fugu_conductor::ConductorFormat::parse(&s)
                .ok_or("--conductor-format must be threelist or toolscale")?,
            None => fugu_conductor::ConductorFormat::ThreeList,
        };
        println!("[serve] engine: Fugu-Ultra (Conductor workflow-DAG, format={format:?})");
        Engine::Ultra { make_conductor, slot_labels, format }
    } else {
        // Fugu (TRINITY): real candle Qwen3 router (--model) shared, or the mock.
        let make_router: Box<dyn Fn() -> Box<dyn Router + Send> + Send + Sync> =
            match arg(&args, "--model") {
                Some(model_dir) => {
                    let model_dir = PathBuf::from(model_dir);
                    let adapted_dir = arg(&args, "--adapted")
                        .map(PathBuf::from)
                        .unwrap_or_else(|| model_dir.join("../checkpoints"));
                    let head_path = arg(&args, "--head")
                        .map(PathBuf::from)
                        .unwrap_or_else(|| model_dir.join("../router_head.safetensors"));
                    let apply_svf = !args.iter().any(|a| a == "--no-svf"); // SVF (100%/100%) by default
                    println!("[serve] loading candle Qwen3 router from {} (apply_svf={apply_svf}) …", model_dir.display());
                    let backbone = Qwen3Backbone::load(&model_dir, &adapted_dir, apply_svf)?;
                    let head = load_router_head(&head_path)?;
                    let shared = SharedRouter::new(Box::new(FuguRouter::new(backbone, head, 0)));
                    println!("[serve] router: candle Qwen3-0.6B + trained head (shared, resident)");
                    Box::new(move || Box::new(shared.clone()))
                }
                None => {
                    println!("[serve] router: MockRouter (pass --model for the real Qwen3 router)");
                    Box::new(|| Box::new(MockRouter::new()))
                }
            };
        println!("[serve] engine: Fugu (TRINITY step_trinity)");
        Engine::Trinity(make_router)
    };

    // inbound auth: require a bearer token on /v1/* when set. NEVER printed.
    let auth_token = std::env::var("FUGU_SERVE_API_KEY").ok().filter(|s| !s.is_empty());
    if auth_token.is_none() {
        eprintln!("[serve] WARNING: FUGU_SERVE_API_KEY unset — /v1/* is UNAUTHENTICATED \
                   (dev only; set it before exposing the port)");
    } else {
        println!("[serve] inbound auth: bearer token required on /v1/*");
    }
    let auth_token_is_none = auth_token.is_none();

    let state = Arc::new(
        AppState::new(engine, make_worker, cfg, "fugu".to_string(), max_inflight, timeout_secs)
            .with_auth(auth_token),
    );

    let app = build_app(state);
    // default to loopback (safer); bind 0.0.0.0 only behind a TLS-terminating
    // proxy. Override with --bind / FUGU_SERVE_BIND.
    let bind = arg(&args, "--bind")
        .or_else(|| std::env::var("FUGU_SERVE_BIND").ok())
        .unwrap_or_else(|| "127.0.0.1".to_string());
    // FAIL-SAFE: refuse to expose an UNAUTHENTICATED service on a non-loopback
    // interface (e.g. the container's 0.0.0.0) unless explicitly forced. This
    // turns the "exposed + no key" footgun into a startup error, not silent risk.
    let loopback = bind.starts_with("127.")
        || bind == "localhost"
        || bind == "::1"
        || bind.starts_with("[::1]");
    let allow_insecure = args.iter().any(|a| a == "--allow-insecure");
    if !loopback && auth_token_is_none && !allow_insecure {
        return Err(format!(
            "refusing to bind non-loopback `{bind}` without FUGU_SERVE_API_KEY \
             (unauthenticated /v1/* would be world-reachable). Set FUGU_SERVE_API_KEY, \
             bind 127.0.0.1, or pass --allow-insecure to override."
        )
        .into());
    }
    let addr = format!("{bind}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    println!("[serve] Fugu listening on {addr} — POST /v1/chat/completions");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

/// Resolve on SIGINT (Ctrl-C) OR SIGTERM. SIGTERM is what Docker/k8s send to stop
/// a container, so handling only SIGINT would make graceful shutdown a no-op there.
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut s) => {
                s.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
    println!("\n[serve] shutting down");
}
