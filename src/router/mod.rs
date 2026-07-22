//! TRINITY Router — core routing component.
//!
//! The router uses a small backbone model (Qwen3-0.6B) with a linear
//! classification head to decide **which worker** and **which role** should
//! handle an incoming query.  The router itself *never* generates a response.
//!
//! ## Data flow
//!
//! ```text
//! messages  ──▶  format_messages_raw  ──▶  backbone forward
//!                                                │
//!                                          h ∈ ℝ^{hidden_dim}
//!                                                │
//!                                                ▼
//!                                      scores = softmax(W_head · h + b)
//!                                                │
//!                                  ┌─────────────┼─────────────┐
//!                                  ▼             ▼             ▼
//!                              worker 0      worker 1      worker N
//! ```
//!
//! The backbone is selected from [`RouterConfig`]: local Candle Qwen3, a remote
//! hidden-state endpoint, or the deterministic mock used by tests and
//! weight-free development.

use crate::config::RouterConfig;
use crate::error::{FuguError, Result};
use crate::model::{
    CandleQwen3Engine, InferenceEngine, MockInferenceEngine, RemoteInferenceClient,
};
use crate::types::{AgentMask, AgentRole, Message, RoutingDecision, WorkerId};

use ndarray::{s, Array1, Array2};
use ndarray_rand::rand_distr::Uniform;
use ndarray_rand::RandomExt;
use rand::distributions::{Distribution, WeightedIndex};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tracing::{debug, info, warn};

// ---------------------------------------------------------------------------
// SafetensorsMetadata
// ---------------------------------------------------------------------------

/// Lightweight metadata extracted from a `.safetensors` model file.
///
/// In a production build this would be populated by parsing the safetensors
/// header (a JSON blob at the start of the file).  For now it records the
/// file path and a list of expected tensor names so that downstream code can
/// verify the model layout before attempting weight loading.
#[derive(Debug, Clone)]
pub struct SafetensorsMetadata {
    /// Path to the safetensors file on disk.
    pub model_path: PathBuf,
    /// Names of tensors that the router expects to find.
    pub expected_tensors: Vec<String>,
    /// Whether the file was found and is readable.
    pub file_present: bool,
}

impl SafetensorsMetadata {
    /// Attempt to load metadata from the given path.
    ///
    /// If the file does not exist the metadata is still created but
    /// `file_present` will be `false`, allowing callers to fall back to
    /// random initialisation.
    pub fn from_path(path: &Path) -> Self {
        let file_present = path.exists() && path.is_file();

        // These are the tensor names the TRINITY linear head expects.
        let expected_tensors = vec![
            "router.head.weight".to_string(),
            "router.head.bias".to_string(),
        ];

        if file_present {
            info!(path = %path.display(), "Safetensors file found");
        } else {
            warn!(
                path = %path.display(),
                "Safetensors file not found — will fall back to random weights"
            );
        }

        Self {
            model_path: path.to_path_buf(),
            expected_tensors,
            file_present,
        }
    }
}

// ---------------------------------------------------------------------------
// LinearHead
// ---------------------------------------------------------------------------

/// Output layout used by the router head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadLayout {
    /// Legacy Rust prototype: `num_workers * num_roles` joint rows.
    Joint,
    /// Published OpenFugu checkpoint: independent worker rows followed by role
    /// rows, for `num_workers + num_roles` rows total.
    Split,
}

/// Linear classification head that maps a hidden-state vector to worker and
/// role scores.
///
/// The weight matrix has shape `(num_workers * num_roles, hidden_dim)` and
/// the bias has shape `(num_workers * num_roles,)`.
///
/// Index layout (row-major, C order):
///
/// ```text
/// index = worker_index * num_roles + role_index
/// ```
///
/// where role indices follow the [`AgentRole`] enum ordering:
/// `Worker = 0`, `Thinker = 1`, `Verifier = 2`.
#[derive(Debug, Clone)]
pub struct LinearHead {
    /// Weight matrix. Row count depends on [`HeadLayout`].
    pub weight: Array2<f32>,
    /// Bias vector. Published OpenFugu heads are bias-free, represented here by
    /// an all-zero vector so the forward path remains uniform.
    pub bias: Array1<f32>,
    /// Number of candidate workers.
    pub num_workers: usize,
    /// Number of roles (always 3: Worker, Thinker, Verifier).
    pub num_roles: usize,
    /// Hidden-state dimensionality (e.g. 1024 for Qwen3-0.6B).
    pub hidden_dim: usize,
    /// Whether rows are joint pairs or independent worker/role logits.
    pub layout: HeadLayout,
}

impl LinearHead {
    /// Create a linear head with Xavier-uniform random weights.
    ///
    /// This is useful for unit tests and smoke-testing the routing pipeline
    /// before real weights are available.
    pub fn from_random(num_workers: usize, num_roles: usize, hidden_dim: usize) -> Self {
        let out_dim = num_workers * num_roles;

        // Xavier-style initialisation: uniform in [-limit, limit]
        let limit = (6.0 / (out_dim + hidden_dim) as f64).sqrt() as f32;
        let weight = Array2::random((out_dim, hidden_dim), Uniform::new(-limit, limit));
        let bias = Array1::zeros(out_dim);

        Self {
            weight,
            bias,
            num_workers,
            num_roles,
            hidden_dim,
            layout: HeadLayout::Joint,
        }
    }

    /// Create a bias-free split head with Xavier-uniform random weights.
    pub fn from_random_split(num_workers: usize, num_roles: usize, hidden_dim: usize) -> Self {
        let out_dim = num_workers + num_roles;
        let limit = (6.0 / (out_dim + hidden_dim) as f64).sqrt() as f32;
        Self {
            weight: Array2::random((out_dim, hidden_dim), Uniform::new(-limit, limit)),
            bias: Array1::zeros(out_dim),
            num_workers,
            num_roles,
            hidden_dim,
            layout: HeadLayout::Split,
        }
    }

    /// Load a linear head from a `.safetensors` file.
    ///
    /// Parses the safetensors container directly (no external crate). The file
    /// layout is `[u64 header_len little-endian][JSON header][raw tensor bytes]`.
    /// Reads the two expected **F32** tensors:
    ///
    /// - `router.head.weight` — shape `[num_workers * num_roles, hidden_dim]`
    /// - `router.head.bias`   — shape `[num_workers * num_roles]`
    ///
    /// dtype and shape are validated against the arguments; any mismatch,
    /// missing tensor, or malformed container returns a [`FuguError::Router`].
    pub fn from_safetensors(
        path: &Path,
        num_workers: usize,
        num_roles: usize,
        hidden_dim: usize,
    ) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let out_dim = num_workers * num_roles;
        let (weight, bias) = parse_head_tensors(&bytes, out_dim, hidden_dim)?;
        Ok(Self {
            weight,
            bias,
            num_workers,
            num_roles,
            hidden_dim,
            layout: HeadLayout::Joint,
        })
    }

    /// Load the published OpenFugu bias-free head.
    ///
    /// The official artifact stores `trinity_router_head` as F32 with shape
    /// `[num_workers + num_roles, hidden_dim]` (7 + 3 rows for Qwen3-0.6B), not
    /// a Cartesian-product head.
    pub fn from_openfugu_safetensors(
        path: &Path,
        num_workers: usize,
        num_roles: usize,
        hidden_dim: usize,
    ) -> Result<Self> {
        let tensors = crate::model::safetensors::read_file(path)?;
        let tensor = tensors.get("trinity_router_head").ok_or_else(|| {
            FuguError::Router("safetensors: missing tensor 'trinity_router_head'".to_string())
        })?;
        let out_dim = num_workers + num_roles;
        if tensor.shape != [out_dim, hidden_dim] {
            return Err(FuguError::Router(format!(
                "safetensors: tensor 'trinity_router_head' shape {:?} != expected [{out_dim}, {hidden_dim}]",
                tensor.shape
            )));
        }
        let weight = Array2::from_shape_vec((out_dim, hidden_dim), tensor.data.clone())
            .map_err(|e| FuguError::Router(format!("router head reshape failed: {e}")))?;
        Ok(Self {
            weight,
            bias: Array1::zeros(out_dim),
            num_workers,
            num_roles,
            hidden_dim,
            layout: HeadLayout::Split,
        })
    }

    /// Forward pass: compute logits then apply softmax according to the head
    /// layout. Split heads normalise worker and role logits independently.
    pub fn forward(&self, hidden_state: &Array1<f32>) -> Array1<f32> {
        self.forward_with_mask(hidden_state, None)
    }

    /// Forward pass with optional agent mask.
    ///
    /// When `mask` is `Some`, unavailable agents (where mask[i] == false)
    /// have their logits set to `-inf` before softmax, effectively zeroing
    /// their probability. The mask length must equal `num_workers`.
    #[allow(clippy::needless_range_loop)]
    pub fn forward_with_mask(
        &self,
        hidden_state: &Array1<f32>,
        mask: Option<&AgentMask>,
    ) -> Array1<f32> {
        debug_assert_eq!(
            hidden_state.len(),
            self.hidden_dim,
            "hidden state dimension mismatch: expected {}, got {}",
            self.hidden_dim,
            hidden_state.len(),
        );

        // logits = W · h + b
        let mut logits = self.weight.dot(hidden_state) + &self.bias;

        // Apply agent mask to worker logits. Split heads have one row per
        // worker; legacy joint heads have one row per (worker, role) pair.
        if let Some(mask) = mask {
            debug_assert_eq!(
                mask.len(),
                self.num_workers,
                "agent mask length ({}) must equal num_workers ({})",
                mask.len(),
                self.num_workers,
            );
            match self.layout {
                HeadLayout::Joint => {
                    for w in 0..self.num_workers {
                        if !mask[w] {
                            for r in 0..self.num_roles {
                                logits[w * self.num_roles + r] = f32::NEG_INFINITY;
                            }
                        }
                    }
                }
                HeadLayout::Split => {
                    for w in 0..self.num_workers {
                        if !mask[w] {
                            logits[w] = f32::NEG_INFINITY;
                        }
                    }
                }
            }
        }

        match self.layout {
            HeadLayout::Joint => softmax(&logits),
            HeadLayout::Split => {
                let worker = softmax(&logits.slice(s![..self.num_workers]).to_owned());
                let role = softmax(&logits.slice(s![self.num_workers..]).to_owned());
                let mut scores = Array1::zeros(self.num_workers + self.num_roles);
                scores.slice_mut(s![..self.num_workers]).assign(&worker);
                scores.slice_mut(s![self.num_workers..]).assign(&role);
                scores
            }
        }
    }

    /// Decompose the flat joint probability vector into marginal worker
    /// scores and marginal role scores.
    ///
    /// Returns `(worker_scores, role_scores)` where:
    /// - `worker_scores` has length `num_workers`
    /// - `role_scores` has length `num_roles`
    #[allow(clippy::needless_range_loop)]
    pub fn split_scores(&self, scores: &Array1<f32>) -> (Vec<f32>, Vec<f32>) {
        if self.layout == HeadLayout::Split {
            return (
                scores.slice(s![..self.num_workers]).to_vec(),
                scores.slice(s![self.num_workers..]).to_vec(),
            );
        }

        let mut worker_scores = vec![0.0f32; self.num_workers];
        let mut role_scores = vec![0.0f32; self.num_roles];

        for w in 0..self.num_workers {
            for r in 0..self.num_roles {
                let idx = w * self.num_roles + r;
                let p = scores[idx];
                worker_scores[w] += p;
                role_scores[r] += p;
            }
        }

        (worker_scores, role_scores)
    }
}

// ---------------------------------------------------------------------------
// safetensors parsing (no external crate)
// ---------------------------------------------------------------------------

/// Expected tensor name for the router head weight matrix.
const ST_HEAD_WEIGHT: &str = "router.head.weight";
/// Expected tensor name for the router head bias vector.
const ST_HEAD_BIAS: &str = "router.head.bias";

/// One tensor entry as described by the safetensors JSON header.
#[derive(Debug, serde::Deserialize)]
struct StHeaderEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// Parse `router.head.weight` / `router.head.bias` out of a safetensors buffer.
///
/// Validates the 8-byte length prefix, JSON header bounds, tensor presence,
/// F32 dtype, exact shape, and byte-length consistency before materialising
/// the ndarray tensors. Returns `(weight[out_dim, hidden_dim], bias[out_dim])`.
fn parse_head_tensors(
    bytes: &[u8],
    out_dim: usize,
    hidden_dim: usize,
) -> Result<(Array2<f32>, Array1<f32>)> {
    if bytes.len() < 8 {
        return Err(FuguError::Router(
            "safetensors: file smaller than 8-byte header length prefix".to_string(),
        ));
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let header_end = 8usize
        .checked_add(header_len)
        .ok_or_else(|| FuguError::Router("safetensors: header length overflow".to_string()))?;
    if bytes.len() < header_end {
        return Err(FuguError::Router(format!(
            "safetensors: truncated header (need {header_end} bytes, have {})",
            bytes.len()
        )));
    }
    let header: HashMap<String, serde_json::Value> = serde_json::from_slice(&bytes[8..header_end])?;
    let data = &bytes[header_end..];

    let load = |name: &str, expect: &[usize]| -> Result<Vec<f32>> {
        let raw_entry = header
            .get(name)
            .ok_or_else(|| FuguError::Router(format!("safetensors: missing tensor '{name}'")))?;
        let entry: StHeaderEntry = serde_json::from_value(raw_entry.clone())?;
        if entry.dtype != "F32" {
            return Err(FuguError::Router(format!(
                "safetensors: tensor '{name}' dtype {} unsupported (only F32; \
                 convert the router head to fp32 before loading)",
                entry.dtype
            )));
        }
        if entry.shape != expect {
            return Err(FuguError::Router(format!(
                "safetensors: tensor '{name}' shape {:?} != expected {expect:?}",
                entry.shape
            )));
        }
        let [start, end] = entry.data_offsets;
        if end < start || end > data.len() {
            return Err(FuguError::Router(format!(
                "safetensors: tensor '{name}' data_offsets [{start},{end}] out of range \
                 (data section is {} bytes)",
                data.len()
            )));
        }
        let raw = &data[start..end];
        let n: usize = expect.iter().product();
        if raw.len() != n * 4 {
            return Err(FuguError::Router(format!(
                "safetensors: tensor '{name}' byte length {} != {} (elems*4)",
                raw.len(),
                n * 4
            )));
        }
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    };

    let w = load(ST_HEAD_WEIGHT, &[out_dim, hidden_dim])?;
    let b = load(ST_HEAD_BIAS, &[out_dim])?;

    let weight = Array2::from_shape_vec((out_dim, hidden_dim), w)
        .map_err(|e| FuguError::Router(format!("safetensors: weight reshape failed: {e}")))?;
    Ok((weight, Array1::from_vec(b)))
}

// ---------------------------------------------------------------------------
// TrinityRouter
// ---------------------------------------------------------------------------

/// The TRINITY router — selects the best worker and role for a given query.
///
/// # Examples
///
/// ```rust,no_run
/// use fugufork::router::TrinityRouter;
/// use fugufork::types::{Message, WorkerId};
///
/// // Quick test router with random weights
/// let worker_ids: Vec<WorkerId> = (0..7)
///     .map(|i| WorkerId(format!("worker_{i}")))
///     .collect();
/// let router = TrinityRouter::from_random(7, &worker_ids, 1024);
///
/// let messages = vec![Message::user("What is 2 + 2?")];
/// # tokio_test::block_on(async {
/// let decision = router.route(&messages).await.unwrap();
/// println!("Selected worker: {}", decision.worker_id);
/// # });
/// ```
pub struct TrinityRouter {
    /// Router configuration (dimensions, paths, etc.).
    config: RouterConfig,
    /// Safetensors metadata (present only when loading from a file).
    metadata: Option<SafetensorsMetadata>,
    /// Linear classification head.
    head: LinearHead,
    /// Ordered list of worker IDs that the head scores over.
    worker_ids: Vec<WorkerId>,
    /// Hidden-state backend used by every routing decision.
    inference: Arc<dyn InferenceEngine>,
}

impl TrinityRouter {
    // -- constructors -------------------------------------------------------

    /// Load a router from the paths specified in `config`.
    ///
    /// If `config.model_path` points to an existing safetensors file, the
    /// `router.head.weight` / `router.head.bias` tensors are parsed and loaded
    /// into the [`LinearHead`]. If the file is absent, or parsing fails (bad
    /// dtype/shape/layout), the head falls back to random weights and a warning
    /// is emitted — loading is best-effort and never aborts router creation.
    ///
    /// Worker IDs are generated as `"worker_0"`, `"worker_1"`, … based on
    /// `config.num_workers`.
    pub fn load(config: &RouterConfig) -> Result<Self> {
        let worker_ids: Vec<WorkerId> = (0..config.num_workers)
            .map(|i| WorkerId(format!("worker_{i}")))
            .collect();

        Self::load_with_worker_ids(config, worker_ids)
    }

    /// Load a router whose output slots map to explicit worker IDs.
    ///
    /// The published head scores *ordered slots*. Production worker IDs often
    /// differ from `worker_0`, `worker_1`, …, so callers constructing a real
    /// pool must pass its IDs in the same order as the configured pool. This
    /// prevents a successful route from failing later with `InvalidWorkerId`.
    pub fn load_with_worker_ids(config: &RouterConfig, worker_ids: Vec<WorkerId>) -> Result<Self> {
        config.validate_runtime()?;

        if config.hidden_dim == 0 {
            return Err(FuguError::Config(
                "router.hidden_dim must be greater than zero".to_string(),
            ));
        }
        if config.num_roles != 3 {
            return Err(FuguError::Config(format!(
                "router.num_roles must be 3 (Worker/Thinker/Verifier), got {}",
                config.num_roles
            )));
        }
        if worker_ids.len() != config.num_workers {
            return Err(FuguError::Config(format!(
                "router.num_workers is {}, but the ordered worker pool contains {} entries",
                config.num_workers,
                worker_ids.len()
            )));
        }
        if worker_ids.is_empty() {
            return Err(FuguError::Config(
                "router requires at least one worker".to_string(),
            ));
        }
        let mut unique = std::collections::HashSet::new();
        if let Some(duplicate) = worker_ids.iter().find(|id| !unique.insert(id.0.as_str())) {
            return Err(FuguError::Config(format!(
                "worker ID '{}' appears more than once",
                duplicate.0
            )));
        }

        let metadata = config
            .head_path
            .as_ref()
            .or(config.model_path.as_ref())
            .map(|p| SafetensorsMetadata::from_path(p));

        if !config.require_real {
            if config.model_dir.is_some()
                && config.head_path.is_none()
                && config.model_path.is_none()
            {
                warn!(
                    "A real Candle backbone was configured without a router head; \
                     routing will use random development weights. Set head_path or \
                     enable require_real."
                );
            }
            if config.head_path.is_some()
                && config.model_dir.is_none()
                && config.inference_url.is_none()
            {
                warn!(
                    "A real router head was configured without a real/remote backbone; \
                     routing will use deterministic mock hidden states. Set model_dir or \
                     enable require_real."
                );
            }
        }

        // `head_path` is the published bias-free 10-row OpenFugu head and is
        // strict: an explicitly configured production artifact must load.
        // `model_path` retains the prototype's best-effort joint-head behavior.
        let head = if let Some(path) = config.head_path.as_ref() {
            let head = LinearHead::from_openfugu_safetensors(
                path,
                config.num_workers,
                config.num_roles,
                config.hidden_dim,
            )?;
            info!(path = %path.display(), "Loaded published OpenFugu router head");
            head
        } else {
            match metadata {
                Some(ref meta) if meta.file_present => {
                    match LinearHead::from_safetensors(
                        &meta.model_path,
                        config.num_workers,
                        config.num_roles,
                        config.hidden_dim,
                    ) {
                        Ok(h) => {
                            info!(
                                path = %meta.model_path.display(),
                                "Loaded router head from safetensors"
                            );
                            h
                        }
                        Err(e) => {
                            warn!(
                                path = %meta.model_path.display(),
                                error = %e,
                                "Failed to parse safetensors head — falling back to random weights"
                            );
                            LinearHead::from_random(
                                config.num_workers,
                                config.num_roles,
                                config.hidden_dim,
                            )
                        }
                    }
                }
                _ => LinearHead::from_random_split(
                    config.num_workers,
                    config.num_roles,
                    config.hidden_dim,
                ),
            }
        };

        let inference: Arc<dyn InferenceEngine> = if let Some(model_dir) = config.model_dir.as_ref()
        {
            Arc::new(CandleQwen3Engine::load(
                model_dir,
                config.adapted_weights_path.as_deref(),
                config.apply_svf,
                config.max_sequence_length,
            )?)
        } else if let Some(url) = config.inference_url.as_ref() {
            Arc::new(RemoteInferenceClient::new(
                url.clone(),
                config.inference_api_key.clone(),
                config.hidden_dim,
            ))
        } else {
            Arc::new(MockInferenceEngine::new(config.hidden_dim))
        };

        if inference.hidden_dim() != head.hidden_dim {
            return Err(FuguError::Config(format!(
                "router head hidden dimension {} does not match {} backend dimension {}",
                head.hidden_dim,
                inference.backend_name(),
                inference.hidden_dim(),
            )));
        }

        info!(
            num_workers = config.num_workers,
            num_roles = config.num_roles,
            hidden_dim = config.hidden_dim,
            backend = inference.backend_name(),
            "TrinityRouter initialised"
        );

        Ok(Self {
            config: config.clone(),
            metadata,
            head,
            worker_ids,
            inference,
        })
    }

    /// Create a router with random weights for testing.
    ///
    /// # Arguments
    ///
    /// * `num_workers` — number of candidate workers.
    /// * `worker_ids`  — explicit worker identifiers (must have length `num_workers`).
    /// * `hidden_dim`  — hidden-state dimensionality.
    ///
    /// # Panics
    ///
    /// Panics if `worker_ids.len() != num_workers`.
    pub fn from_random(num_workers: usize, worker_ids: &[WorkerId], hidden_dim: usize) -> Self {
        assert_eq!(
            worker_ids.len(),
            num_workers,
            "worker_ids length ({}) must equal num_workers ({})",
            worker_ids.len(),
            num_workers,
        );

        let num_roles = 3; // Worker, Thinker, Verifier

        let config = RouterConfig {
            hidden_dim,
            num_workers,
            num_roles,
            ..RouterConfig::default()
        };

        let head = LinearHead::from_random(num_workers, num_roles, hidden_dim);

        info!(
            num_workers,
            num_roles, hidden_dim, "TrinityRouter created with random weights (test mode)"
        );

        Self {
            config,
            metadata: None,
            head,
            worker_ids: worker_ids.to_vec(),
            inference: Arc::new(MockInferenceEngine::new(hidden_dim)),
        }
    }

    // -- routing ------------------------------------------------------------

    /// Route a conversation to the best worker and role.
    ///
    /// ## Steps
    ///
    /// 1. Encode messages with [`format_messages_raw`] (the raw
    ///    `"role: content\n"` format that the router was trained on).
    /// 2. Run the configured backbone to obtain `h ∈ ℝ^{hidden_dim}`.
    /// 3. Apply the linear head to get a probability distribution over
    ///    `(worker, role)` pairs.
    /// 4. Marginalise to get per-worker and per-role scores.
    /// 5. Select the best worker and best role and return a
    ///    [`RoutingDecision`].
    pub async fn route(&self, messages: &[Message]) -> Result<RoutingDecision> {
        self.route_with_mask(messages, None).await
    }

    /// Route with an optional agent mask.
    ///
    /// When `mask` is `Some`, only agents where `mask[i] == true` are
    /// eligible for selection.  This implements the adaptive k-of-n pool
    /// from upstream OpenFugu.
    pub async fn route_with_mask(
        &self,
        messages: &[Message],
        mask: Option<&AgentMask>,
    ) -> Result<RoutingDecision> {
        if messages.is_empty() {
            return Err(FuguError::Router(
                "Cannot route an empty message list".into(),
            ));
        }

        if self.worker_ids.is_empty() {
            return Err(FuguError::Router(
                "No workers registered in the router".into(),
            ));
        }

        validate_agent_mask(mask, self.worker_ids.len())?;

        // The engine owns the exact raw transcript encoding/tokenization path.
        let hidden = self.inference.extract_hidden_state(messages).await?;
        debug!(
            dim = hidden.dim(),
            backend = self.inference.backend_name(),
            "Hidden state extracted"
        );
        self.route_from_hidden(&hidden.vector, mask)
    }

    /// Route with softmax sampling, matching OpenFugu's serving-time policy.
    ///
    /// Evaluation and the `route` CLI intentionally use deterministic argmax;
    /// the per-step HTTP coordinator uses this sampled path by default.
    pub async fn route_with_mask_sampled(
        &self,
        messages: &[Message],
        mask: Option<&AgentMask>,
    ) -> Result<RoutingDecision> {
        if messages.is_empty() {
            return Err(FuguError::Router(
                "Cannot route an empty message list".into(),
            ));
        }
        validate_agent_mask(mask, self.worker_ids.len())?;
        let hidden = self.inference.extract_hidden_state(messages).await?;
        self.route_from_hidden_sampled(&hidden.vector, mask)
    }

    /// Apply the router head to a precomputed hidden state.
    ///
    /// This is useful for cached-feature training and numerical parity tests;
    /// normal callers should use [`Self::route`] so the configured inference
    /// backend is always exercised.
    pub fn route_from_hidden(
        &self,
        hidden_state: &Array1<f32>,
        mask: Option<&AgentMask>,
    ) -> Result<RoutingDecision> {
        self.route_from_hidden_mode(hidden_state, mask, false)
    }

    /// Apply the router head and sample worker/role independently from their
    /// softmax distributions.
    pub fn route_from_hidden_sampled(
        &self,
        hidden_state: &Array1<f32>,
        mask: Option<&AgentMask>,
    ) -> Result<RoutingDecision> {
        self.route_from_hidden_mode(hidden_state, mask, true)
    }

    fn route_from_hidden_mode(
        &self,
        hidden_state: &Array1<f32>,
        mask: Option<&AgentMask>,
        sample: bool,
    ) -> Result<RoutingDecision> {
        if hidden_state.len() != self.head.hidden_dim {
            return Err(FuguError::Router(format!(
                "hidden state dimension {} does not match router head dimension {}",
                hidden_state.len(),
                self.head.hidden_dim,
            )));
        }
        validate_agent_mask(mask, self.worker_ids.len())?;

        // Step 3 — linear head forward (with optional agent mask)
        let joint_scores = self.head.forward_with_mask(hidden_state, mask);

        // Step 4 — marginalise
        let (worker_scores_vec, role_scores_vec) = self.head.split_scores(&joint_scores);

        // Build score maps
        let worker_scores: HashMap<WorkerId, f32> = self
            .worker_ids
            .iter()
            .zip(worker_scores_vec.iter())
            .map(|(id, &score)| (id.clone(), score))
            .collect();

        let roles = all_roles();
        let role_scores: HashMap<AgentRole, f32> = roles
            .iter()
            .zip(role_scores_vec.iter())
            .map(|(&role, &score)| (role, score))
            .collect();

        // Step 5 — select best worker and role
        let best_worker_idx = choose_index(&worker_scores_vec, sample)?;
        let best_role_idx = choose_index(&role_scores_vec, sample)?;

        let best_worker_id = self.worker_ids[best_worker_idx].clone();
        let best_role = roles[best_role_idx];

        info!(
            worker = %best_worker_id,
            role = %best_role,
            "Routing decision made"
        );

        Ok(RoutingDecision {
            worker_id: best_worker_id,
            role: best_role,
            worker_scores,
            role_scores,
            suggested_role_override: None,
            suggestion: None,
        })
    }

    // -- accessors ----------------------------------------------------------

    /// Reference to the router configuration.
    pub fn config(&self) -> &RouterConfig {
        &self.config
    }

    /// Reference to the safetensors metadata, if loaded from a file.
    pub fn metadata(&self) -> Option<&SafetensorsMetadata> {
        self.metadata.as_ref()
    }

    /// Reference to the linear head.
    pub fn head(&self) -> &LinearHead {
        &self.head
    }

    /// Replace the router head with a trained flat head-only vector.
    ///
    /// Upstream `serve --head` replaces (rather than adds to) the head loaded
    /// from the base vector while retaining the base SVF adaptation.
    pub fn replace_head_vector(&mut self, values: &[f32]) -> Result<()> {
        let expected = self.head.weight.len();
        if values.len() != expected {
            return Err(FuguError::Router(format!(
                "head vector length {} does not match head weight size {}",
                values.len(),
                expected
            )));
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(FuguError::Router(
                "head vector contains NaN or infinity".to_string(),
            ));
        }
        for (weight, value) in self.head.weight.iter_mut().zip(values) {
            *weight = *value;
        }
        self.head.bias.fill(0.0);
        info!(
            len = values.len(),
            "Replaced router head with trained vector"
        );
        Ok(())
    }

    /// Cheaply clone the router (sharing the loaded backbone) and replace its
    /// head. This is the candidate construction path used by rollout training.
    pub fn clone_with_head_vector(&self, values: &[f32]) -> Result<Self> {
        let mut cloned = Self {
            config: self.config.clone(),
            metadata: self.metadata.clone(),
            head: self.head.clone(),
            worker_ids: self.worker_ids.clone(),
            inference: Arc::clone(&self.inference),
        };
        cloned.replace_head_vector(values)?;
        Ok(cloned)
    }

    /// Flatten the current head in row-major order.
    pub fn head_vector(&self) -> Vec<f32> {
        self.head.weight.iter().copied().collect()
    }

    /// Add a flat delta vector to the current head.
    ///
    /// This is retained for explicit experimental deltas. Serving's `--head`
    /// flag uses [`Self::replace_head_vector`] to match upstream semantics.
    ///
    /// The vector is interpreted in row-major order over the head weight matrix
    /// of shape `(num_workers * num_roles, hidden_dim)`; its length must equal
    /// `num_workers * num_roles * hidden_dim`.
    pub fn overlay_head_vector(&mut self, values: &[f32]) -> Result<()> {
        let expected = self.head.weight.len();
        if values.len() != expected {
            return Err(FuguError::Router(format!(
                "head vector length {} does not match head weight size {} \
                 (num_workers*num_roles*hidden_dim)",
                values.len(),
                expected
            )));
        }
        for (w, &v) in self.head.weight.iter_mut().zip(values.iter()) {
            *w += v;
        }
        info!(
            len = values.len(),
            "Overlaid head-only vector onto router head"
        );
        Ok(())
    }

    /// The ordered list of worker IDs.
    pub fn worker_ids(&self) -> &[WorkerId] {
        &self.worker_ids
    }

    /// Number of registered workers.
    pub fn num_workers(&self) -> usize {
        self.worker_ids.len()
    }

    /// Name of the active hidden-state backend.
    pub fn inference_backend(&self) -> &str {
        self.inference.backend_name()
    }
}

// ---------------------------------------------------------------------------
// Free helpers
// ---------------------------------------------------------------------------

/// Numerically stable softmax over a 1-D array.
fn softmax(logits: &Array1<f32>) -> Array1<f32> {
    let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let shifted = logits.mapv(|x| x - max_val);
    let exp = shifted.mapv(f32::exp);
    let sum = exp.sum();
    if sum > 0.0 {
        exp / sum
    } else {
        // Degenerate case — return uniform distribution.
        let n = logits.len() as f32;
        exp.mapv(|_| 1.0 / n)
    }
}

fn choose_index(scores: &[f32], sample: bool) -> Result<usize> {
    if scores.is_empty() {
        return Err(FuguError::Router("cannot choose from empty scores".into()));
    }
    if sample {
        let distribution = WeightedIndex::new(scores).map_err(|error| {
            FuguError::Router(format!("invalid routing probability distribution: {error}"))
        })?;
        Ok(distribution.sample(&mut rand::thread_rng()))
    } else {
        Ok(scores
            .iter()
            .enumerate()
            .fold(
                (0usize, f32::NEG_INFINITY),
                |(best_i, best_score), (index, score)| {
                    if *score > best_score {
                        (index, *score)
                    } else {
                        (best_i, best_score)
                    }
                },
            )
            .0)
    }
}

fn validate_agent_mask(mask: Option<&AgentMask>, num_workers: usize) -> Result<()> {
    if let Some(mask) = mask {
        if mask.len() != num_workers {
            return Err(FuguError::Router(format!(
                "agent mask length {} does not match worker count {num_workers}",
                mask.len()
            )));
        }
        if !mask.iter().any(|enabled| *enabled) {
            return Err(FuguError::Router(
                "agent mask disables every worker".to_string(),
            ));
        }
    }
    Ok(())
}

/// Return all [`AgentRole`] variants in the canonical order that matches
/// the linear head's index layout (`Worker = 0, Thinker = 1, Verifier = 2`).
fn all_roles() -> [AgentRole; 3] {
    [AgentRole::Worker, AgentRole::Thinker, AgentRole::Verifier]
}

/// Parse a `<suggested_role>` tag from thinker output.
///
/// Upstream format: `<suggested_role>worker</suggested_role>`
///
/// Returns `None` if the tag is absent or the role is unrecognised.
pub fn parse_suggested_role(text: &str) -> Option<AgentRole> {
    let inner = extract_tag_ascii_case_insensitive(text, "suggested_role")?.trim();
    match inner.to_lowercase().as_str() {
        "worker" | "solver" => Some(AgentRole::Worker),
        "thinker" | "think" => Some(AgentRole::Thinker),
        "verifier" | "verify" => Some(AgentRole::Verifier),
        _ => {
            debug!(role = inner, "Unrecognised suggested_role tag value");
            None
        }
    }
}

/// Parse a `<suggestion>` tag from thinker output.
///
/// Upstream format: `<suggestion>...</suggestion>`
///
/// Returns `None` if the tag is absent.
pub fn parse_suggestion(text: &str) -> Option<String> {
    let inner = extract_tag_ascii_case_insensitive(text, "suggestion")?.trim();
    if inner.is_empty() {
        None
    } else {
        Some(inner.to_string())
    }
}

/// Extract `<think>...</think>` content from solver output and accumulate as
/// `<reference_thought_N>` tags.
///
/// Returns `(stripped_text, collected_thoughts)` where `stripped_text`
/// has the <think> blocks removed.
pub fn extract_think_blocks(text: &str) -> (String, Vec<String>) {
    let mut thoughts = Vec::new();
    let mut result = String::new();
    let mut pos = 0;
    let lower = text.to_ascii_lowercase();

    loop {
        let think_start = lower[pos..].find("<think>");
        let Some(start_offset) = think_start else {
            result.push_str(&text[pos..]);
            break;
        };
        let abs_start = pos + start_offset;
        result.push_str(&text[pos..abs_start]);

        let search_from = abs_start + "<think>".len();
        let think_end = lower[search_from..].find("</think>");
        let Some(end_offset) = think_end else {
            // No closing tag — treat rest as thought
            let thought = text[search_from..].trim().to_string();
            if !thought.is_empty() {
                thoughts.push(thought);
            }
            break;
        };
        let abs_end = search_from + end_offset;
        let thought = text[search_from..abs_end].trim().to_string();
        if !thought.is_empty() {
            thoughts.push(thought);
        }
        pos = abs_end + "</think>".len();
    }

    (result.trim().to_string(), thoughts)
}

fn extract_tag_ascii_case_insensitive<'a>(text: &'a str, tag: &str) -> Option<&'a str> {
    let lower = text.to_ascii_lowercase();
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let content_start = lower.find(&open)? + open.len();
    let content_end = lower[content_start..].find(&close)? + content_start;
    Some(&text[content_start..content_end])
}

/// Format accumulated reference thoughts as a prefix block.
///
/// Each thought is wrapped in `<reference_thought_N>...</reference_thought_N>`.
pub fn format_reference_thoughts(thoughts: &[String]) -> String {
    let mut out = String::new();
    for (i, thought) in thoughts.iter().enumerate() {
        out.push_str(&format!(
            "<reference_thought_{}>\n{}\n</reference_thought_{}>\n\n",
            i, thought, i,
        ));
    }
    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn test_worker_ids(n: usize) -> Vec<WorkerId> {
        (0..n).map(|i| WorkerId(format!("worker_{i}"))).collect()
    }

    #[test]
    fn test_linear_head_random() {
        let head = LinearHead::from_random(7, 3, 1024);
        assert_eq!(head.weight.shape(), &[21, 1024]);
        assert_eq!(head.bias.len(), 21);
    }

    #[test]
    fn test_linear_head_forward_sums_to_one() {
        let head = LinearHead::from_random(5, 3, 128);
        let h = Array1::random(128, Uniform::new(-1.0f32, 1.0));
        let probs = head.forward(&h);
        let sum: f32 = probs.sum();
        assert!(
            (sum - 1.0).abs() < 1e-5,
            "softmax output should sum to 1, got {sum}"
        );
    }

    #[test]
    fn test_split_scores_marginals() {
        let head = LinearHead::from_random(4, 3, 64);
        let h = Array1::random(64, Uniform::new(-1.0f32, 1.0));
        let probs = head.forward(&h);
        let (ws, rs) = head.split_scores(&probs);

        let worker_sum: f32 = ws.iter().sum();
        let role_sum: f32 = rs.iter().sum();

        assert!(
            (worker_sum - 1.0).abs() < 1e-5,
            "worker marginals should sum to 1, got {worker_sum}"
        );
        assert!(
            (role_sum - 1.0).abs() < 1e-5,
            "role marginals should sum to 1, got {role_sum}"
        );
    }

    #[test]
    fn test_softmax_basic() {
        let logits = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        let probs = softmax(&logits);
        let sum: f32 = probs.sum();
        assert!((sum - 1.0).abs() < 1e-6);
        // Probabilities should be monotonically increasing
        assert!(probs[0] < probs[1]);
        assert!(probs[1] < probs[2]);
    }

    #[test]
    fn test_softmax_numerical_stability() {
        // Large logits that would overflow exp() without the max-shift trick.
        let logits = Array1::from_vec(vec![1000.0, 1001.0, 1002.0]);
        let probs = softmax(&logits);
        let sum: f32 = probs.sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(probs.iter().all(|&p| p.is_finite()));
    }

    #[test]
    fn test_from_random() {
        let ids = test_worker_ids(5);
        let router = TrinityRouter::from_random(5, &ids, 256);
        assert_eq!(router.num_workers(), 5);
        assert_eq!(router.worker_ids().len(), 5);
        assert!(router.metadata().is_none());
    }

    #[tokio::test]
    async fn test_route_basic() {
        let ids = test_worker_ids(3);
        let router = TrinityRouter::from_random(3, &ids, 128);

        let messages = vec![
            Message::system("You are a helpful assistant."),
            Message::user("What is the capital of France?"),
        ];

        let decision = router.route(&messages).await.unwrap();

        // The selected worker must be one of the registered workers.
        assert!(ids.contains(&decision.worker_id));
        // Worker scores should have one entry per worker.
        assert_eq!(decision.worker_scores.len(), 3);
        // Role scores should have one entry per role.
        assert_eq!(decision.role_scores.len(), 3);
    }

    #[tokio::test]
    async fn test_route_deterministic() {
        let ids = test_worker_ids(4);
        let router = TrinityRouter::from_random(4, &ids, 128);

        let messages = vec![Message::user("Compute 42 * 17")];

        let d1 = router.route(&messages).await.unwrap();
        let d2 = router.route(&messages).await.unwrap();

        assert_eq!(d1.worker_id, d2.worker_id);
        assert_eq!(d1.role, d2.role);
    }

    #[tokio::test]
    async fn test_route_empty_messages_errors() {
        let ids = test_worker_ids(2);
        let router = TrinityRouter::from_random(2, &ids, 64);
        let result = router.route(&[]).await;
        assert!(result.is_err());
    }

    #[test]
    fn test_split_head_agent_mask_does_not_touch_role_rows() {
        let head = LinearHead::from_random_split(3, 3, 8);
        let hidden = Array1::zeros(8);
        let mask = vec![false, true, false];
        let scores = head.forward_with_mask(&hidden, Some(&mask));
        let (workers, roles) = head.split_scores(&scores);
        assert_eq!(workers, vec![0.0, 1.0, 0.0]);
        assert!((roles.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(roles.iter().all(|score| score.is_finite()));
    }

    #[test]
    fn test_route_from_hidden_rejects_invalid_masks() {
        let ids = test_worker_ids(2);
        let router = TrinityRouter::from_random(2, &ids, 8);
        let hidden = Array1::zeros(8);
        assert!(router
            .route_from_hidden(&hidden, Some(&vec![true]))
            .is_err());
        assert!(router
            .route_from_hidden(&hidden, Some(&vec![false, false]))
            .is_err());
    }

    #[test]
    fn test_load_default_config() {
        let config = RouterConfig::default();
        let router = TrinityRouter::load(&config).unwrap();
        assert_eq!(router.num_workers(), config.num_workers);
        assert_eq!(router.inference_backend(), "mock-deterministic");
    }

    #[test]
    fn test_load_with_explicit_worker_ids() {
        let config = RouterConfig {
            num_workers: 2,
            hidden_dim: 8,
            ..RouterConfig::default()
        };
        let ids = vec![WorkerId("alpha".into()), WorkerId("beta".into())];
        let router = TrinityRouter::load_with_worker_ids(&config, ids.clone()).unwrap();
        assert_eq!(router.worker_ids(), ids);
    }

    #[test]
    fn test_load_rejects_worker_count_mismatch() {
        let config = RouterConfig {
            num_workers: 2,
            hidden_dim: 8,
            ..RouterConfig::default()
        };
        assert!(
            TrinityRouter::load_with_worker_ids(&config, vec![WorkerId("only-one".into())])
                .is_err()
        );
    }

    #[test]
    fn test_all_roles_order() {
        let roles = all_roles();
        assert_eq!(roles[0], AgentRole::Worker);
        assert_eq!(roles[1], AgentRole::Thinker);
        assert_eq!(roles[2], AgentRole::Verifier);
    }

    #[test]
    fn test_overlay_head_vector_adds() {
        let ids = test_worker_ids(2);
        let mut router = TrinityRouter::from_random(2, &ids, 8);
        let before = router.head().weight.clone();
        let expected_len = before.len(); // 2*3*8 = 48
        let overlay = vec![1.0f32; expected_len];
        router.overlay_head_vector(&overlay).unwrap();
        let after = router.head().weight.clone();
        // Every element should have increased by exactly 1.0.
        for (b, a) in before.iter().zip(after.iter()) {
            assert!((a - b - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn test_overlay_head_vector_length_mismatch_errors() {
        let ids = test_worker_ids(2);
        let mut router = TrinityRouter::from_random(2, &ids, 8);
        let bad = vec![0.0f32; 7];
        assert!(router.overlay_head_vector(&bad).is_err());
    }

    #[test]
    fn test_replace_head_vector_replaces_and_zeros_bias() {
        let ids = test_worker_ids(2);
        let mut router = TrinityRouter::from_random(2, &ids, 8);
        router.head.bias.fill(3.0);
        let values: Vec<f32> = (0..router.head().weight.len())
            .map(|index| index as f32 / 10.0)
            .collect();
        router.replace_head_vector(&values).unwrap();
        assert!(router
            .head()
            .weight
            .iter()
            .zip(&values)
            .all(|(actual, expected)| actual == expected));
        assert!(router.head().bias.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn test_sampled_route_respects_mask() {
        let ids = test_worker_ids(3);
        let router = TrinityRouter::from_random(3, &ids, 8);
        let hidden = Array1::zeros(8);
        let mask = vec![false, true, false];
        for _ in 0..20 {
            let decision = router
                .route_from_hidden_sampled(&hidden, Some(&mask))
                .unwrap();
            assert_eq!(decision.worker_id, ids[1]);
        }
    }

    #[test]
    fn test_role_tags_are_ascii_case_insensitive() {
        assert_eq!(
            parse_suggested_role("<SUGGESTED_ROLE>Solver</SUGGESTED_ROLE>"),
            Some(AgentRole::Worker)
        );
        assert_eq!(
            parse_suggestion("<Suggestion>be precise</Suggestion>"),
            Some("be precise".to_string())
        );
        let (stripped, thoughts) = extract_think_blocks("before<THINK>hidden</THINK>after");
        assert_eq!(stripped, "beforeafter");
        assert_eq!(thoughts, vec!["hidden"]);
    }

    #[test]
    fn test_reference_thought_formatter_is_zero_based_like_coordinator() {
        let formatted = format_reference_thoughts(&["first".into(), "second".into()]);
        assert!(formatted.contains("<reference_thought_0>\nfirst\n</reference_thought_0>"));
        assert!(formatted.contains("<reference_thought_1>\nsecond\n</reference_thought_1>"));
        assert!(!formatted.contains("reference_thought_2"));
    }

    #[test]
    fn test_safetensors_metadata_missing_file() {
        let meta = SafetensorsMetadata::from_path(Path::new("/nonexistent/model.safetensors"));
        assert!(!meta.file_present);
        assert_eq!(meta.expected_tensors.len(), 2);
    }

    // -- safetensors real weight loading -----------------------------------

    /// Build a minimal valid safetensors buffer with both head tensors.
    fn st_buf(out_dim: usize, hidden: usize, w: &[f32], b: &[f32], dtype: &str) -> Vec<u8> {
        let w_bytes = out_dim * hidden * 4;
        let b_bytes = out_dim * 4;
        let header = format!(
            "{{\"router.head.weight\":{{\"dtype\":\"{dtype}\",\"shape\":[{out_dim},{hidden}],\
             \"data_offsets\":[0,{we}]}},\
             \"router.head.bias\":{{\"dtype\":\"{dtype}\",\"shape\":[{out_dim}],\
             \"data_offsets\":[{we},{be}]}}}}",
            we = w_bytes,
            be = w_bytes + b_bytes,
        );
        let mut buf = (header.len() as u64).to_le_bytes().to_vec();
        buf.extend_from_slice(header.as_bytes());
        for &x in w {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        for &x in b {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        buf
    }

    fn tmp(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("fugufork_st_{name}"));
        std::fs::write(&p, bytes).unwrap();
        p
    }

    #[test]
    fn test_from_safetensors_roundtrip() {
        // 2 workers * 3 roles = 6 rows, hidden_dim = 4
        let w: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let b: Vec<f32> = vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
        let path = tmp("roundtrip.safetensors", &st_buf(6, 4, &w, &b, "F32"));

        let head = LinearHead::from_safetensors(&path, 2, 3, 4).unwrap();
        assert_eq!(head.weight.shape(), &[6, 4]);
        assert_eq!(head.bias.len(), 6);
        assert_eq!(head.weight[[0, 0]], 0.0);
        assert_eq!(head.weight[[5, 3]], 23.0); // last element = row5col3 = 5*4+3
        assert_eq!(head.bias[5], 60.0);

        // forward still works with loaded weights
        let h = Array1::from_vec(vec![1.0f32; 4]);
        let probs = head.forward(&h);
        assert_eq!(probs.len(), 6);
        let sum: f32 = probs.sum();
        assert!((sum - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_from_safetensors_wrong_shape_errors() {
        let w: Vec<f32> = vec![0.0; 24];
        let b: Vec<f32> = vec![0.0; 6];
        // File declares hidden=4, but we ask for hidden=5 → shape mismatch.
        let path = tmp("wrongshape.safetensors", &st_buf(6, 4, &w, &b, "F32"));
        let err = LinearHead::from_safetensors(&path, 2, 3, 5).unwrap_err();
        assert!(err.to_string().contains("shape"), "got: {err}");
    }

    #[test]
    fn test_from_safetensors_bf16_unsupported() {
        let w: Vec<f32> = vec![0.0; 24];
        let b: Vec<f32> = vec![0.0; 6];
        let path = tmp("bf16.safetensors", &st_buf(6, 4, &w, &b, "BF16"));
        let err = LinearHead::from_safetensors(&path, 2, 3, 4).unwrap_err();
        assert!(err.to_string().contains("unsupported"), "got: {err}");
    }

    #[test]
    fn test_from_safetensors_missing_tensor() {
        // Header with only the weight tensor, bias omitted.
        let w_bytes = 6 * 4 * 4;
        let header = format!(
            "{{\"router.head.weight\":{{\"dtype\":\"F32\",\"shape\":[6,4],\
             \"data_offsets\":[0,{w_bytes}]}}}}"
        );
        let mut buf = (header.len() as u64).to_le_bytes().to_vec();
        buf.extend_from_slice(header.as_bytes());
        buf.extend_from_slice(&vec![0u8; w_bytes]);
        let path = tmp("missing.safetensors", &buf);

        let err = LinearHead::from_safetensors(&path, 2, 3, 4).unwrap_err();
        assert!(
            err.to_string()
                .contains("missing tensor 'router.head.bias'"),
            "got: {err}"
        );
    }

    #[test]
    fn test_load_falls_back_to_random_on_bad_file() {
        // A non-safetensors garbage file must not abort router creation.
        let path = tmp("garbage.safetensors", b"not a safetensors file at all");
        let config = RouterConfig {
            model_path: Some(path),
            hidden_dim: 4,
            num_workers: 2,
            num_roles: 3,
            ..RouterConfig::default()
        };
        let router = TrinityRouter::load(&config).unwrap();
        assert_eq!(router.head.weight.shape(), &[6, 4]);
    }

    #[test]
    fn test_load_reads_real_head_via_config() {
        let w: Vec<f32> = (0..24).map(|i| (i as f32) * 0.5).collect();
        let b: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let path = tmp("viaconfig.safetensors", &st_buf(6, 4, &w, &b, "F32"));
        let config = RouterConfig {
            model_path: Some(path),
            hidden_dim: 4,
            num_workers: 2,
            num_roles: 3,
            ..RouterConfig::default()
        };
        let router = TrinityRouter::load(&config).unwrap();
        assert_eq!(router.head.weight[[1, 0]], 2.0); // row1col0 = idx4 = 4*0.5
        assert_eq!(router.head.bias[0], 1.0);
    }
}
