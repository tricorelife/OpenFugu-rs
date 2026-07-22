//! FuguFork — Rust rewrite of OpenFugu.
//!
//! An open-source LLM orchestration engine inspired by Sakana AI's Fugu/TRINITY.
//!
//! # Usage
//!
//! ```bash
//! # Start the server with default configuration
//! fugufork serve
//!
//! # Start with a custom config file
//! fugufork serve --config config.toml
//!
//! # Run a single routing test
//! fugufork route --message "What is the capital of France?"
//! ```

use std::net::SocketAddr;
use std::sync::Arc;

use clap::{Parser, Subcommand};
use tracing::{info, warn};
use tracing_subscriber::{fmt, EnvFilter};

use fugufork::conductor::Conductor;
use fugufork::config::AppConfig;
use fugufork::model::npy;
use fugufork::router::TrinityRouter;
use fugufork::server::create_app_with_config;
use fugufork::train::mock::{train_mock_router, MockTrainOptions};
use fugufork::train::rollout::{load_training_tasks, train_head_rollouts, RolloutTrainOptions};
use fugufork::types::{Message, WorkerId};
use fugufork::ultra::{plan_with_worker, DagExecutor, LocalConductor, UltraOrchestrator};
use fugufork::verification::{verify, VerifyOptions};
use fugufork::workers::WorkerPool;

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Parser)]
#[command(
    name = "fugufork",
    version,
    about = "FuguFork — open-source LLM orchestration engine (Rust rewrite of OpenFugu)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Download and SHA-256 verify the real router artifacts.
    Fetch {
        /// Destination artifact directory.
        #[arg(long, default_value = "artifacts")]
        output: String,

        /// Skip the 1.5GB Qwen3 backbone when it is already available.
        #[arg(long, default_value_t = false)]
        skip_backbone: bool,
    },

    /// Start the HTTP server (OpenAI-compatible API)
    Serve {
        /// Path to TOML configuration file
        #[arg(short, long)]
        config: Option<String>,

        /// Override bind host
        #[arg(long)]
        host: Option<String>,

        /// Override bind port
        #[arg(short, long)]
        port: Option<u16>,

        /// Replace the router head with a trained one-dimensional .npy vector
        /// or JSON f32 array before serving.
        #[arg(long)]
        head: Option<String>,

        /// Require a configured non-mock worker pool.
        #[arg(long, default_value_t = false)]
        require_workers: bool,

        /// Require a complete local Candle router artifact set; refuse mock
        /// inference and random-head fallbacks.
        #[arg(long, default_value_t = false)]
        require_real_router: bool,

        /// Comma-separated local Hugging Face Qwen3 model directories. The
        /// router's worker slots reuse these models round-robin without APIs.
        #[arg(long, value_name = "CSV")]
        local_models: Option<String>,

        /// Maximum concurrent generations per distinct local model.
        #[arg(long, default_value_t = 1)]
        local_max_concurrent: usize,
    },

    /// Run a single routing decision (for debugging)
    Route {
        /// Message to route
        #[arg(short, long)]
        message: String,

        /// Path to TOML configuration file
        #[arg(short, long)]
        config: Option<String>,

        /// Require a complete local Candle router artifact set.
        #[arg(long, default_value_t = false)]
        require_real_router: bool,
    },

    /// Run a Fugu-Ultra workflow end-to-end (local Conductor + local pool)
    Ultra {
        /// The query to solve via a planned workflow DAG
        #[arg(short, long)]
        message: String,

        /// Path to TOML configuration file
        #[arg(short, long)]
        config: Option<String>,

        /// Comma-separated local Hugging Face Qwen3 model directories.
        #[arg(long, value_name = "CSV")]
        local_models: Option<String>,

        /// Maximum concurrent generations per distinct local model.
        #[arg(long, default_value_t = 1)]
        local_max_concurrent: usize,
    },

    /// Verify the real Candle router against OpenFugu's 37-case fixture.
    Verify {
        /// Artifact root containing qwen3-0.6b/, checkpoints/, and the head.
        #[arg(long)]
        artifacts: String,

        /// Optional fixture path (defaults below the artifact root).
        #[arg(long)]
        fixture: Option<String>,

        /// Run the base Qwen3 model without adapted SVF matrices.
        #[arg(long, default_value_t = false)]
        no_svf: bool,
    },

    /// Train the router head with real per-step terminal-reward rollouts.
    TrainHead {
        /// JSON array or JSONL tasks with `question` and numeric `answer`.
        #[arg(long)]
        tasks: String,

        /// Path to TOML configuration (real router artifacts and workers).
        #[arg(short, long)]
        config: Option<String>,

        /// Optional starting head (.npy or JSON); otherwise use configured head.
        #[arg(long)]
        head: Option<String>,

        /// Output path for the best deployable one-dimensional .npy head.
        #[arg(long, default_value = "trinity_perstep.npy")]
        output: String,

        /// Maximum number of tasks loaded from the file.
        #[arg(long)]
        task_limit: Option<usize>,

        /// Number of sep-CMA-ES generations.
        #[arg(long, default_value_t = 6)]
        generations: usize,

        /// Initial sep-CMA-ES step size.
        #[arg(long, default_value_t = 0.3)]
        sigma: f64,

        /// Maximum coordinator turns in each fitness rollout.
        #[arg(long, default_value_t = 4)]
        max_turns: usize,

        /// Train against a fixed random k-of-n worker subset per task.
        #[arg(long)]
        adaptive_k: Option<usize>,

        /// Reproducible optimizer and mask seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,

        /// Comma-separated local Hugging Face Qwen3 worker directories.
        #[arg(long, value_name = "CSV")]
        local_models: Option<String>,

        /// Maximum concurrent generations per distinct local model.
        #[arg(long, default_value_t = 1)]
        local_max_concurrent: usize,

        /// Explicitly permit mock/remote router fallbacks for plumbing tests.
        #[arg(long, default_value_t = false)]
        allow_development_router: bool,

        /// Explicitly permit the in-process mock worker pool.
        #[arg(long, default_value_t = false)]
        allow_mock_workers: bool,
    },

    /// Run the upstream-compatible backbone-free sep-CMA-ES training proof.
    TrainMock {
        /// Number of sep-CMA-ES generations.
        #[arg(long, default_value_t = 60)]
        iterations: usize,

        /// Initial sep-CMA-ES step size.
        #[arg(long, default_value_t = 0.3)]
        sigma: f64,

        /// Synthetic tasks per repeated candidate evaluation.
        #[arg(long, default_value_t = 64)]
        tasks: usize,

        /// Repeated evaluations used to reduce Bernoulli reward noise.
        #[arg(long, default_value_t = 4)]
        repeats: usize,

        /// Reproducible world and optimizer seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,

        /// Output path for the 112-value synthetic head proof.
        #[arg(long, default_value = "trinity_mock.npy")]
        output: String,
    },

    /// Show configuration and exit
    Config {
        /// Path to TOML configuration file
        #[arg(short, long)]
        config: Option<String>,
    },
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Initialise structured logging
    fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("info,fugufork=debug")),
        )
        .with_target(false)
        .init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Fetch {
            output,
            skip_backbone,
        } => cmd_fetch(output, skip_backbone).await?,

        Commands::Serve {
            config,
            host,
            port,
            head,
            require_workers,
            require_real_router,
            local_models,
            local_max_concurrent,
        } => {
            cmd_serve(
                config,
                host,
                port,
                head,
                require_workers,
                require_real_router,
                local_models,
                local_max_concurrent,
            )
            .await?
        }

        Commands::Route {
            message,
            config,
            require_real_router,
        } => cmd_route(message, config, require_real_router).await?,

        Commands::Ultra {
            message,
            config,
            local_models,
            local_max_concurrent,
        } => cmd_ultra(message, config, local_models, local_max_concurrent).await?,

        Commands::Verify {
            artifacts,
            fixture,
            no_svf,
        } => cmd_verify(artifacts, fixture, no_svf).await?,

        Commands::TrainHead {
            tasks,
            config,
            head,
            output,
            task_limit,
            generations,
            sigma,
            max_turns,
            adaptive_k,
            seed,
            local_models,
            local_max_concurrent,
            allow_development_router,
            allow_mock_workers,
        } => {
            cmd_train_head(
                tasks,
                config,
                head,
                output,
                task_limit,
                generations,
                sigma,
                max_turns,
                adaptive_k,
                seed,
                local_models,
                local_max_concurrent,
                allow_development_router,
                allow_mock_workers,
            )
            .await?
        }

        Commands::TrainMock {
            iterations,
            sigma,
            tasks,
            repeats,
            seed,
            output,
        } => cmd_train_mock(iterations, sigma, tasks, repeats, seed, output)?,

        Commands::Config { config } => cmd_config(config)?,
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Sub-commands
// ---------------------------------------------------------------------------

async fn cmd_fetch(output: String, skip_backbone: bool) -> anyhow::Result<()> {
    let destination = std::path::PathBuf::from(output);
    let summary = fugufork::artifacts::fetch_all(&destination, skip_backbone).await?;
    println!(
        "Artifacts ready at {} (downloaded {}, reused {})",
        destination.display(),
        summary.downloaded,
        summary.reused
    );
    Ok(())
}

/// Start the HTTP server.
#[allow(clippy::too_many_arguments)]
async fn cmd_serve(
    config_path: Option<String>,
    host: Option<String>,
    port: Option<u16>,
    head_path: Option<String>,
    require_workers: bool,
    require_real_router: bool,
    local_models: Option<String>,
    local_max_concurrent: usize,
) -> anyhow::Result<()> {
    let mut app_config = AppConfig::load(config_path.as_deref())?;
    app_config.router.require_real |= require_real_router;
    let host = host.unwrap_or_else(|| app_config.server.host.clone());
    let port = port.unwrap_or(app_config.server.port);
    let worker_ids = configured_worker_ids(&app_config)?;

    info!(
        host = %host,
        port = port,
        num_workers = app_config.workers.pool.len(),
        conductor_enabled = app_config.conductor.enabled,
        require_workers,
        require_real_router = app_config.router.require_real,
        local_models = local_models.is_some(),
        "Starting FuguFork server"
    );

    // Build the TRINITY router
    let mut router = TrinityRouter::load_with_worker_ids(&app_config.router, worker_ids.clone())?;

    // A trained head replaces the base head while retaining base SVF weights.
    if let Some(path) = head_path {
        let values = load_head_vector(&path)?;
        router.replace_head_vector(&values)?;
        info!(path = %path, len = values.len(), "Applied trained --head");
    }

    // Build the worker pool
    let worker_pool = build_worker_pool(
        &app_config,
        &worker_ids,
        local_models.as_deref(),
        local_max_concurrent,
        require_workers,
    )?;

    // Build the Conductor
    let conductor = Arc::new(Conductor::new(
        router,
        worker_pool,
        app_config.conductor.clone(),
    ));

    // Build the axum app
    let app = create_app_with_config(conductor, &app_config.server)?;

    // Bind and serve
    let addr: SocketAddr = format!("{}:{}", host, port).parse()?;
    info!(%addr, "FuguFork server listening");

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    Ok(())
}

/// Run a single routing decision for debugging.
async fn cmd_route(
    message: String,
    config_path: Option<String>,
    require_real_router: bool,
) -> anyhow::Result<()> {
    let mut app_config = AppConfig::load(config_path.as_deref())?;
    app_config.router.require_real |= require_real_router;
    let worker_ids = configured_worker_ids(&app_config)?;
    let router = TrinityRouter::load_with_worker_ids(&app_config.router, worker_ids)?;

    let messages = vec![Message::user(message)];

    let decision = router.route(&messages).await?;

    println!("┌─ Routing Decision ────────────────────────────");
    println!("│ Selected worker : {}", decision.worker_id);
    println!("│ Selected role   : {}", decision.role);
    println!("│");
    println!("│ Worker scores:");
    let mut sorted_workers: Vec<_> = decision.worker_scores.iter().collect();
    sorted_workers.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap_or(std::cmp::Ordering::Equal));
    for (id, score) in sorted_workers {
        let bar_len = (score * 40.0) as usize;
        let bar = "█".repeat(bar_len);
        println!("│   {:<20} {:.4} {}", id, score, bar);
    }
    println!("│");
    println!("│ Role scores:");
    let mut sorted_roles: Vec<_> = decision.role_scores.iter().collect();
    sorted_roles.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap_or(std::cmp::Ordering::Equal));
    for (role, score) in sorted_roles {
        let bar_len = (score * 40.0) as usize;
        let bar = "█".repeat(bar_len);
        println!("│   {:<20} {:.4} {}", role, score, bar);
    }
    println!("└───────────────────────────────────────────────");

    Ok(())
}

/// Run a Fugu-Ultra workflow end-to-end using the local heuristic Conductor.
async fn cmd_ultra(
    message: String,
    config_path: Option<String>,
    local_models: Option<String>,
    local_max_concurrent: usize,
) -> anyhow::Result<()> {
    let app_config = AppConfig::load(config_path.as_deref())?;

    let worker_ids = configured_worker_ids(&app_config)?;

    let worker_pool = build_worker_pool(
        &app_config,
        &worker_ids,
        local_models.as_deref(),
        local_max_concurrent,
        false,
    )?;

    let worker_pool = Arc::new(worker_pool);
    let executor = DagExecutor::new(Arc::clone(&worker_pool), worker_ids.clone());

    println!("┌─ Fugu-Ultra Workflow ─────────────────────────");
    println!("│ Query: {message}");

    let result = if let Some(conductor_id) = app_config.conductor.dag_model.as_deref() {
        let workflow = plan_with_worker(
            &worker_pool,
            &WorkerId(conductor_id.to_string()),
            &message,
            &worker_ids,
        )
        .await?;
        executor.execute(&workflow, &message).await?
    } else {
        let orchestrator = UltraOrchestrator::new(LocalConductor, executor);
        orchestrator.run(&message).await?
    };

    for step in &result.steps {
        println!("│");
        println!(
            "│ Step {} (worker slot {}, sees {:?})",
            step.idx, step.agent_id, step.sees
        );
        println!("│   subtask: {}", step.subtask);
        let preview: String = step.reply.chars().take(160).collect();
        println!("│   reply  : {preview}");
    }
    println!("│");
    println!("│ Final answer:");
    println!("│   {}", result.final_text);
    println!("└───────────────────────────────────────────────");

    Ok(())
}

/// Verify real Qwen3/Candle routing against the published fixture.
async fn cmd_verify(
    artifacts: String,
    fixture: Option<String>,
    no_svf: bool,
) -> anyhow::Result<()> {
    println!(
        "[verify] loading Candle Qwen3 router ({})",
        if no_svf { "base only" } else { "adapted SVF" }
    );

    let options = VerifyOptions {
        fixture: fixture.map(std::path::PathBuf::from),
        no_svf,
        ..VerifyOptions::new(artifacts)
    };
    let report = verify(&options).await?;
    for miss in &report.misses {
        println!(
            "  case {:02}: agent {}->{} {}, role {}->{} {}",
            miss.case_index,
            miss.expected_agent,
            miss.actual_agent,
            if miss.agent_matches() { "ok" } else { "MISS" },
            miss.expected_role,
            miss.actual_role,
            if miss.role_matches() { "ok" } else { "MISS" }
        );
    }
    println!(
        "[verify] agent {}/{} = {:.1}%",
        report.agent_hits,
        report.cases,
        report.accuracies.agent * 100.0
    );
    println!(
        "[verify] role  {}/{} = {:.1}%",
        report.role_hits,
        report.cases,
        report.accuracies.role * 100.0
    );
    if !report.passed {
        anyhow::bail!("Candle routing parity failed (required agent >=90%, role >=95%)");
    }
    println!("[verify] PASS — Candle backbone is faithful to the checkpoint");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn cmd_train_head(
    tasks_path: String,
    config_path: Option<String>,
    starting_head: Option<String>,
    output: String,
    task_limit: Option<usize>,
    generations: usize,
    sigma: f64,
    max_turns: usize,
    adaptive_k: Option<usize>,
    seed: u64,
    local_models: Option<String>,
    local_max_concurrent: usize,
    allow_development_router: bool,
    allow_mock_workers: bool,
) -> anyhow::Result<()> {
    let mut app_config = AppConfig::load(config_path.as_deref())?;
    app_config.router.require_real = !allow_development_router;
    let worker_ids = configured_worker_ids(&app_config)?;
    let mut router = TrinityRouter::load_with_worker_ids(&app_config.router, worker_ids.clone())?;
    if let Some(path) = starting_head.as_deref() {
        let values = load_head_vector(path)?;
        router.replace_head_vector(&values)?;
    }

    let workers = build_worker_pool(
        &app_config,
        &worker_ids,
        local_models.as_deref(),
        local_max_concurrent,
        !allow_mock_workers,
    )?;

    let mut tasks = load_training_tasks(&tasks_path)?;
    if let Some(limit) = task_limit {
        if limit == 0 {
            anyhow::bail!("--task-limit must be greater than zero");
        }
        tasks.truncate(limit);
    }

    println!(
        "[train-head] tasks={} generations={} sigma={} max_turns={} adaptive_k={:?}",
        tasks.len(),
        generations,
        sigma,
        max_turns,
        adaptive_k
    );
    println!(
        "[train-head] router={} workers={} (fitness evaluations are sequential)",
        router.inference_backend(),
        workers.worker_count()
    );

    let result = train_head_rollouts(
        &router,
        workers,
        app_config.conductor.clone(),
        &tasks,
        RolloutTrainOptions {
            generations,
            sigma,
            seed,
            max_turns,
            adaptive_k,
        },
    )
    .await?;

    npy::write_f32(std::path::Path::new(&output), result.best_head_vector())?;
    println!(
        "[train-head] base_accuracy={:.3} best_accuracy={:.3}",
        result.base_accuracy, result.best_accuracy
    );
    for (generation, accuracy) in result.generation_best_accuracies.iter().enumerate() {
        println!("[train-head] generation {generation}: best_accuracy={accuracy:.3}");
    }
    println!(
        "[train-head] saved {} values to {} ({} candidates, {} task rollouts)",
        result.best_head.len(),
        output,
        result.candidate_evaluations,
        result.task_rollouts
    );
    Ok(())
}

fn cmd_train_mock(
    iterations: usize,
    sigma: f64,
    tasks: usize,
    repeats: usize,
    seed: u64,
    output: String,
) -> anyhow::Result<()> {
    if iterations == 0 {
        anyhow::bail!("--iterations must be greater than zero");
    }
    if !sigma.is_finite() || sigma <= 0.0 {
        anyhow::bail!("--sigma must be finite and greater than zero");
    }
    if tasks == 0 || repeats == 0 {
        anyhow::bail!("--tasks and --repeats must be greater than zero");
    }

    let result = train_mock_router(MockTrainOptions {
        iterations,
        sigma0: sigma,
        tasks_per_repeat: tasks,
        repeats,
        seed,
    });
    let head: Vec<f32> = result.best_head.iter().map(|value| *value as f32).collect();
    npy::write_f32(std::path::Path::new(&output), &head)?;

    println!(
        "[train-mock] reward {:.3} (chance {:.3}, optimal {:.3})",
        result.best_reward, result.chance_reward, result.optimal_reward
    );
    for (domain, (worker, role)) in result
        .learned_workers
        .iter()
        .zip(&result.learned_roles)
        .enumerate()
    {
        println!("[train-mock] domain {domain} -> worker {worker}, role {role}");
    }
    println!(
        "[train-mock] specialists {}/{}; saved {} values to {}",
        result.specialist_hits,
        result.learned_workers.len(),
        head.len(),
        output
    );
    Ok(())
}

fn build_worker_pool(
    config: &AppConfig,
    worker_ids: &[WorkerId],
    local_models: Option<&str>,
    local_max_concurrent: usize,
    require_workers: bool,
) -> anyhow::Result<WorkerPool> {
    if let Some(csv) = local_models {
        if !config.workers.pool.is_empty() {
            anyhow::bail!(
                "--local-models cannot be combined with configured [[workers.pool]] entries"
            );
        }
        let paths = parse_local_model_dirs(csv)?;
        info!(
            models = paths.len(),
            slots = worker_ids.len(),
            local_max_concurrent,
            "Loading API-free local Qwen3 worker pool"
        );
        return Ok(WorkerPool::from_local_qwen3(
            &paths,
            worker_ids.to_vec(),
            config.router.max_sequence_length,
            local_max_concurrent,
        )?);
    }

    if config.workers.pool.is_empty() {
        if require_workers {
            anyhow::bail!(
                "--require-workers was set but neither --local-models nor any \
                 [[workers.pool]] entries were supplied"
            );
        }
        warn!("No workers configured — creating an in-process mock pool");
        return Ok(WorkerPool::from_ids(worker_ids.to_vec()));
    }
    Ok(WorkerPool::new(&config.workers)?)
}

fn parse_local_model_dirs(csv: &str) -> anyhow::Result<Vec<std::path::PathBuf>> {
    let paths: Vec<std::path::PathBuf> = csv
        .split(',')
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
        .map(std::path::PathBuf::from)
        .collect();
    if paths.is_empty() {
        anyhow::bail!("--local-models must contain at least one model directory");
    }
    Ok(paths)
}

fn configured_worker_ids(config: &AppConfig) -> anyhow::Result<Vec<WorkerId>> {
    if config.workers.pool.is_empty() {
        return Ok((0..config.router.num_workers)
            .map(|index| WorkerId(format!("worker_{index}")))
            .collect());
    }
    let ids: Vec<WorkerId> = config
        .workers
        .pool
        .iter()
        .map(|worker| WorkerId(worker.id.clone()))
        .collect();
    if ids.len() != config.router.num_workers {
        anyhow::bail!(
            "router.num_workers={} but [[workers.pool]] has {} entries",
            config.router.num_workers,
            ids.len()
        );
    }
    Ok(ids)
}

/// Load a flat head-only vector from `.npy` (upstream format) or JSON.
fn load_head_vector(path: &str) -> anyhow::Result<Vec<f32>> {
    if std::path::Path::new(path)
        .extension()
        .and_then(|value| value.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("npy"))
    {
        return Ok(npy::read_f32(std::path::Path::new(path))?);
    }
    let data = std::fs::read_to_string(path)?;
    let values: Vec<f32> = serde_json::from_str(&data)?;
    Ok(values)
}

/// Print the resolved configuration.
fn cmd_config(config_path: Option<String>) -> anyhow::Result<()> {
    let mut app_config = AppConfig::load(config_path.as_deref())?;
    for worker in &mut app_config.workers.pool {
        if worker.api_key.is_some() {
            worker.api_key = Some("<redacted>".to_string());
        }
    }

    let toml_str = toml::to_string_pretty(&app_config)?;
    println!("{toml_str}");

    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    info!("Shutdown signal received");
}
