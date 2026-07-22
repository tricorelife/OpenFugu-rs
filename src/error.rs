use thiserror::Error;

/// Core error type for FuguFork
#[derive(Error, Debug)]
pub enum FuguError {
    #[error("Configuration error: {0}")]
    Config(String),

    #[error("Model inference error: {0}")]
    ModelInference(String),

    #[error("Worker error: {0}")]
    Worker(String),

    #[error("Router error: {0}")]
    Router(String),

    #[error("Conductor error: {0}")]
    Conductor(String),

    #[error("Server error: {0}")]
    Server(String),

    #[error("Invalid request: {0}")]
    InvalidRequest(String),

    #[error("Unauthorized")]
    Unauthorized,

    #[error("HTTP request error: {0}")]
    Http(#[from] reqwest::Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Worker pool exhausted: no available workers")]
    PoolExhausted,

    #[error("Invalid worker ID: {0}")]
    InvalidWorkerId(String),

    #[error("Timeout: {0}")]
    Timeout(String),

    #[error("Internal error: {0}")]
    Internal(String),
}

pub type Result<T> = std::result::Result<T, FuguError>;
