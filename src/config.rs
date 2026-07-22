use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

/// Main application configuration
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AppConfig {
    /// Server configuration
    #[serde(default)]
    pub server: ServerConfig,

    /// Router model configuration
    #[serde(default)]
    pub router: RouterConfig,

    /// Worker pool configuration
    #[serde(default)]
    pub workers: WorkersConfig,

    /// Conductor (Fugu-Ultra) configuration
    #[serde(default)]
    pub conductor: ConductorConfig,
}

/// HTTP server configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    /// Bind address
    #[serde(default = "default_host")]
    pub host: String,

    /// Bind port
    #[serde(default = "default_port")]
    pub port: u16,

    /// Request timeout in seconds
    #[serde(default = "default_timeout")]
    pub timeout_secs: u64,

    /// Enable CORS
    #[serde(default = "default_true")]
    pub enable_cors: bool,

    /// Maximum number of orchestration requests executing concurrently.
    #[serde(default = "default_max_inflight")]
    pub max_inflight: usize,

    /// Environment variable containing the inbound bearer token for `/v1/*`.
    /// If omitted, `FUGUFORK_API_KEY` is used when present.
    pub api_key_env: Option<String>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: default_host(),
            port: default_port(),
            timeout_secs: default_timeout(),
            enable_cors: true,
            max_inflight: default_max_inflight(),
            api_key_env: None,
        }
    }
}

fn default_host() -> String {
    "127.0.0.1".to_string()
}

fn default_port() -> u16 {
    8000
}

fn default_timeout() -> u64 {
    120
}

fn default_true() -> bool {
    true
}

fn default_max_inflight() -> usize {
    32
}

/// Router model configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouterConfig {
    /// Refuse development fallbacks and require a complete local OpenFugu
    /// artifact set (`model_dir`, `head_path`, and, when `apply_svf=true`,
    /// `adapted_weights_path`). Enable this for production serving.
    #[serde(default)]
    pub require_real: bool,

    /// Legacy path to a joint `(worker, role)` head safetensors file.
    ///
    /// New deployments should use `head_path`; this field remains for
    /// compatibility with the first Rust prototype.
    pub model_path: Option<PathBuf>,

    /// Directory containing a local Qwen3 model (`config.json`,
    /// `tokenizer.json`, and `model.safetensors`). When set, the router uses
    /// the real Candle backbone instead of the deterministic mock.
    pub model_dir: Option<PathBuf>,

    /// Published OpenFugu router head (`trinity_router_head`, shape
    /// `[num_workers + num_roles, hidden_dim]`).
    pub head_path: Option<PathBuf>,

    /// Directory containing the published SVF-adapted matrix checkpoints.
    /// The local Candle backend replaces the eight matrices that affect the
    /// backbone hidden state before running inference.
    pub adapted_weights_path: Option<PathBuf>,

    /// Apply the published SVF-adapted matrices when
    /// `adapted_weights_path` is configured.
    #[serde(default = "default_true")]
    pub apply_svf: bool,

    /// Maximum transcript length accepted by the local backbone. The Qwen3
    /// RoPE table is capped to this value to avoid allocating for 40k tokens
    /// when router transcripts are short.
    #[serde(default = "default_max_sequence_length")]
    pub max_sequence_length: usize,

    /// Remote inference server URL (alternative to local model)
    pub inference_url: Option<String>,

    /// API key for remote inference server
    pub inference_api_key: Option<String>,

    /// Hidden dimension of the router model
    #[serde(default = "default_hidden_dim")]
    pub hidden_dim: usize,

    /// Number of workers in the pool
    #[serde(default = "default_num_workers")]
    pub num_workers: usize,

    /// Number of roles (worker, thinker, verifier)
    #[serde(default = "default_num_roles")]
    pub num_roles: usize,

    /// Maximum coordination turns
    #[serde(default = "default_max_turns")]
    pub max_turns: usize,

    /// SVF configuration
    #[serde(default)]
    pub svf: SvfConfig,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            require_real: false,
            model_path: None,
            model_dir: None,
            head_path: None,
            adapted_weights_path: None,
            apply_svf: true,
            max_sequence_length: default_max_sequence_length(),
            inference_url: None,
            inference_api_key: None,
            hidden_dim: default_hidden_dim(),
            num_workers: default_num_workers(),
            num_roles: default_num_roles(),
            max_turns: default_max_turns(),
            svf: SvfConfig::default(),
        }
    }
}

impl RouterConfig {
    /// Validate mutually exclusive backends and the opt-in production artifact
    /// contract before any large model files are opened.
    pub fn validate_runtime(&self) -> crate::Result<()> {
        if self.model_dir.is_some() && self.inference_url.is_some() {
            return Err(crate::FuguError::Config(
                "router.model_dir and router.inference_url are mutually exclusive".to_string(),
            ));
        }

        if !self.require_real {
            return Ok(());
        }

        if self.model_dir.is_none() {
            return Err(crate::FuguError::Config(
                "router.require_real=true requires router.model_dir (the local Candle backbone)"
                    .to_string(),
            ));
        }
        if self.head_path.is_none() {
            return Err(crate::FuguError::Config(
                "router.require_real=true requires router.head_path (the published or trained head)"
                    .to_string(),
            ));
        }
        if self.apply_svf && self.adapted_weights_path.is_none() {
            return Err(crate::FuguError::Config(
                "router.require_real=true with router.apply_svf=true requires \
                 router.adapted_weights_path"
                    .to_string(),
            ));
        }

        Ok(())
    }
}

fn default_hidden_dim() -> usize {
    1024
}

fn default_num_workers() -> usize {
    7
}

fn default_num_roles() -> usize {
    3
}

fn default_max_turns() -> usize {
    5
}

fn default_max_sequence_length() -> usize {
    2048
}

/// SVF (Singular Value Fine-tuning) configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SvfConfig {
    /// Path to SVF weight offsets
    pub weights_path: Option<PathBuf>,

    /// Number of matrices to apply SVF to
    #[serde(default = "default_num_svf_matrices")]
    pub num_matrices: usize,

    /// Singular values per matrix
    #[serde(default = "default_singular_values_per_matrix")]
    pub singular_values_per_matrix: usize,
}

impl Default for SvfConfig {
    fn default() -> Self {
        Self {
            weights_path: None,
            num_matrices: default_num_svf_matrices(),
            singular_values_per_matrix: default_singular_values_per_matrix(),
        }
    }
}

fn default_num_svf_matrices() -> usize {
    9
}

fn default_singular_values_per_matrix() -> usize {
    1024
}

/// Worker pool configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkersConfig {
    /// List of worker configurations
    #[serde(default)]
    pub pool: Vec<WorkerConfig>,

    /// Default timeout for worker requests in seconds
    #[serde(default = "default_worker_timeout")]
    pub timeout_secs: u64,

    /// Maximum concurrent requests per worker
    #[serde(default = "default_max_concurrent")]
    pub max_concurrent: usize,
}

impl Default for WorkersConfig {
    fn default() -> Self {
        Self {
            pool: Vec::new(),
            timeout_secs: default_worker_timeout(),
            max_concurrent: default_max_concurrent(),
        }
    }
}

fn default_worker_timeout() -> u64 {
    60
}

fn default_max_concurrent() -> usize {
    10
}

/// Individual worker configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerConfig {
    /// Worker identifier
    pub id: String,

    /// Display name
    pub name: String,

    /// Provider type (openai, anthropic, gemini, etc.)
    pub provider: String,

    /// Model identifier for this provider
    pub model: String,

    /// API endpoint URL
    pub api_url: Option<String>,

    /// API key
    pub api_key: Option<String>,

    /// Preferred secret source: environment variable containing the API key.
    pub api_key_env: Option<String>,

    /// Additional provider-specific options
    #[serde(default)]
    pub options: HashMap<String, serde_json::Value>,
}

/// Conductor (Fugu-Ultra) configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConductorConfig {
    /// Enable conductor mode
    #[serde(default)]
    pub enabled: bool,

    /// Worker-pool ID of the model used for DAG generation. If omitted, the
    /// offline heuristic planner is used.
    pub dag_model: Option<String>,

    /// Maximum DAG depth
    #[serde(default = "default_max_dag_depth")]
    pub max_depth: usize,

    /// Maximum nodes per DAG
    #[serde(default = "default_max_dag_nodes")]
    pub max_nodes: usize,
}

impl Default for ConductorConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            dag_model: None,
            max_depth: default_max_dag_depth(),
            max_nodes: default_max_dag_nodes(),
        }
    }
}

fn default_max_dag_depth() -> usize {
    5
}

fn default_max_dag_nodes() -> usize {
    5
}

impl AppConfig {
    /// Load configuration from a TOML file
    pub fn from_file(path: &str) -> crate::Result<Self> {
        let content = std::fs::read_to_string(path)?;
        let config: Self = toml::from_str(&content)
            .map_err(|e| crate::FuguError::Config(format!("Failed to parse config: {}", e)))?;
        Ok(config)
    }

    /// Load configuration from file or return default
    pub fn load(path: Option<&str>) -> crate::Result<Self> {
        match path {
            Some(p) => Self::from_file(p),
            None => Ok(Self::default()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn development_router_allows_explicit_fallbacks() {
        RouterConfig::default()
            .validate_runtime()
            .expect("development defaults remain runnable");
    }

    #[test]
    fn strict_router_requires_local_backbone_and_head() {
        let mut config = RouterConfig {
            require_real: true,
            ..RouterConfig::default()
        };
        let error = config
            .validate_runtime()
            .expect_err("strict mode must reject the mock backbone");
        assert!(error.to_string().contains("model_dir"));

        config.model_dir = Some("model".into());
        let error = config
            .validate_runtime()
            .expect_err("strict mode must reject a random head");
        assert!(error.to_string().contains("head_path"));

        config.head_path = Some("head.safetensors".into());
        let error = config
            .validate_runtime()
            .expect_err("strict adapted mode needs the adapted matrices");
        assert!(error.to_string().contains("adapted_weights_path"));

        config.adapted_weights_path = Some("checkpoints".into());
        config
            .validate_runtime()
            .expect("the complete strict artifact contract is valid");
    }

    #[test]
    fn strict_base_router_can_disable_adaptation() {
        let config = RouterConfig {
            require_real: true,
            model_dir: Some("model".into()),
            head_path: Some("head.safetensors".into()),
            apply_svf: false,
            ..RouterConfig::default()
        };
        config
            .validate_runtime()
            .expect("base-model verification does not need adapted matrices");
    }

    #[test]
    fn local_and_remote_backbones_are_mutually_exclusive() {
        let config = RouterConfig {
            model_dir: Some("model".into()),
            inference_url: Some("http://127.0.0.1:9000".to_string()),
            ..RouterConfig::default()
        };
        let error = config
            .validate_runtime()
            .expect_err("two backbone sources are ambiguous");
        assert!(error.to_string().contains("mutually exclusive"));
    }
}
