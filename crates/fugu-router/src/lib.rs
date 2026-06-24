// OpenFugu — Apache-2.0. The TRINITY router, faithful to openfugu/mini.py.
//
// This crate is the numerically load-bearing half of Phase 2 and is built so the
// risky parts are testable WITHOUT the 1.2 GB Qwen3-0.6B checkpoint:
//
//   * vector split        19456 -> 9216 SVF offsets + 10240 head  (split_vector)
//   * SVF reconstruction  (U·diag(S·(1+off))·Vᵀ)·(ΣS / Σ(S·(1+off)))  (svf_reconstruct)
//   * bias-free head      logits[10] = head(10,1024) @ h ; split 7 agent / 3 role
//   * raw transcript      "role: content\n…"  (NOT a chat template — decisive)
//
// The one thing that needs real weights — the Qwen3 forward that yields the
// penultimate-token hidden state — is abstracted behind the `Backbone` trait, so
// the whole `Router` impl is exercised now with a MockBackbone. The candle/tch
// backbone (Phase 2b) implements `Backbone` and is gated on the checkpoint.
//
// Numeric strategy (decided in design review): SVF is an OFFLINE build step that
// produces patched safetensors; the serving binary loads patched weights and
// never runs SVD on the hot path. `svf_reconstruct` here is that offline tool's
// core (and is cross-checked against a NumPy golden in the tests).

use fugu_core::{Message, RouteDecision, Role, Router, HEAD_LEN, HEAD_ROWS, HIDDEN, N_AGENTS, SVF_LEN, VEC_LEN};
use nalgebra::DMatrix;

// ---- 1. parameter vector split (mirrors mini.py FuguRouter.__init__) ---------
/// The trainable vector split into SVF singular-value offsets and the head.
#[derive(Clone, Debug)]
pub struct RouterParams {
    /// 9216 SVF offsets (kept f64, as the Python loads the npy as float64).
    pub svf_offsets: Vec<f64>,
    /// 10240 head weights, row-major (10, 1024), as f32 (Python `.float()`).
    pub head: Vec<f32>,
}

/// Split a 19456-float vector: `[0:9216]` SVF offsets, `[9216:19456]` head. [EXEC]
pub fn split_vector(vec: &[f64]) -> Result<RouterParams, String> {
    if vec.len() != VEC_LEN {
        return Err(format!("router vector must be {VEC_LEN} floats, got {}", vec.len()));
    }
    let svf_offsets = vec[..SVF_LEN].to_vec();
    let head = vec[SVF_LEN..].iter().map(|&x| x as f32).collect();
    Ok(RouterParams { svf_offsets, head })
}

/// The 9 matrices SVF adapts, in EXACT Python `state_dict()` order, with shapes
/// `(rows, cols)`. The offsets vector is consumed in this order, 1024 (= min dim)
/// per matrix → 9·1024 = 9216. The Phase 2b weight loader MUST iterate these keys
/// in this order with a shape assert per key — relying on a safetensors/iteration
/// order instead would misalign every offset and silently wreck routing. [EXEC]
/// (ARCHITECTURE.md §1.2: 7 in layer 26 + embed_tokens + lm_head, NOT 9 in L26.)
pub const SVF_KEYS: [(&str, usize, usize); 9] = [
    ("model.embed_tokens.weight", 151936, 1024),
    ("model.layers.26.self_attn.q_proj.weight", 2048, 1024),
    ("model.layers.26.self_attn.k_proj.weight", 1024, 1024),
    ("model.layers.26.self_attn.v_proj.weight", 1024, 1024),
    ("model.layers.26.self_attn.o_proj.weight", 1024, 2048),
    ("model.layers.26.mlp.gate_proj.weight", 3072, 1024),
    ("model.layers.26.mlp.up_proj.weight", 3072, 1024),
    ("model.layers.26.mlp.down_proj.weight", 1024, 3072),
    ("lm_head.weight", 151936, 1024),
];

// ---- 2. SVF reconstruction (mirrors mini.py _apply_svf, trainer.py:1183) ------
/// Scale only the singular values, freeze U/V, energy-preserving renorm:
/// `newW = (U·diag(S·(1+off))·Vᵀ) · (ΣS / Σ(S·(1+off)))`.
/// `offsets.len()` must equal `min(rows, cols)` (one per singular value). [CODE]
///
/// U/V sign conventions cancel in `U·diag·Vᵀ`, so this matches the torch result
/// regardless of the SVD backend's sign choices (verified against NumPy below).
pub fn svf_reconstruct(w: &DMatrix<f64>, offsets: &[f64]) -> Result<DMatrix<f64>, String> {
    let k = w.nrows().min(w.ncols());
    if offsets.len() != k {
        return Err(format!("need {k} offsets (min dim), got {}", offsets.len()));
    }
    // reject non-finite inputs up front — a NaN denominator slips past the `< eps`
    // guard below (NaN compares false), poisoning the whole matrix silently.
    if !w.iter().all(|x| x.is_finite()) || !offsets.iter().all(|x| x.is_finite()) {
        return Err("SVF inputs contain non-finite values".to_string());
    }
    let svd = w.clone().svd(true, true);
    let u = svd.u.ok_or("no U")?;
    let vt = svd.v_t.ok_or("no V^T")?;
    let s = &svd.singular_values;

    let energy: f64 = s.iter().sum();
    // an all-zero (or zero-energy) matrix has nothing to scale — return it as-is
    // rather than hitting 0/0.
    if energy.abs() <= f64::EPSILON {
        return Ok(w.clone());
    }
    let scaled: Vec<f64> = s.iter().zip(offsets).map(|(&sv, &off)| sv * (off + 1.0)).collect();
    let new_energy: f64 = scaled.iter().sum();

    // Energy-preserving renorm divides by Σ(S·scale); offsets driving that sum to
    // ~0 (e.g. an offset < -1) would yield inf/NaN weights. Use a SCALE-RELATIVE
    // threshold (absolute 1e-12 is meaningless for a matrix of any magnitude) and
    // fail loudly instead of emitting a poisoned matrix. (Real Fugu offsets are
    // tiny — std ~0.097 — so this never trips in practice; negative scaling is
    // permitted, matching the Python which scales singular values unconditionally.)
    let renorm = energy / new_energy;
    if new_energy.abs() <= f64::EPSILON * energy.abs().max(1.0) || !renorm.is_finite() {
        return Err(format!("SVF renorm denominator degenerate ({new_energy:e}); offsets bad"));
    }

    let diag = DMatrix::from_diagonal(&nalgebra::DVector::from_vec(scaled));
    Ok((u * diag * vt) * renorm)
}

// ---- 3. bias-free head (mirrors mini.py route) -------------------------------
/// `logits[r] = Σ_i head[r*1024+i] · hidden[i]` for the 10 head rows.
pub fn route_logits(head: &[f32], hidden: &[f32]) -> Vec<f32> {
    assert_eq!(head.len(), HEAD_LEN, "head must be {HEAD_LEN} floats");
    assert_eq!(hidden.len(), HIDDEN, "hidden must be {HIDDEN} floats");
    (0..HEAD_ROWS)
        .map(|r| {
            let row = &head[r * HIDDEN..(r + 1) * HIDDEN];
            row.iter().zip(hidden).map(|(&a, &b)| a * b).sum::<f32>()
        })
        .collect()
}

/// Split the 10 logits into 7 agent + 3 role (mirrors core.py:901). [CODE]
pub fn split_logits(logits: &[f32]) -> (Vec<f32>, Vec<f32>) {
    (logits[..N_AGENTS].to_vec(), logits[N_AGENTS..].to_vec())
}

/// argmax (eval behavior). First-max wins on ties, matching `np.argmax`.
/// Panics on an empty slice (the agent/role slices are never empty).
pub fn argmax(xs: &[f32]) -> usize {
    assert!(!xs.is_empty(), "argmax on empty slice");
    let mut best = 0;
    for (i, &v) in xs.iter().enumerate() {
        if v > xs[best] {
            best = i;
        }
    }
    best
}

/// Mask out agents not offered this turn (adaptive k-of-n): set to -inf. [CODE]
/// `mask` must have exactly `N_AGENTS` entries with at least one `true` — a
/// short mask (silent `zip` truncation) or an all-false mask would route to a
/// `-inf` (masked) slot.
pub fn apply_agent_mask(agent_logits: &mut [f32], mask: &[bool]) {
    assert_eq!(mask.len(), N_AGENTS, "agent mask must have {N_AGENTS} entries");
    assert!(mask.iter().any(|&k| k), "agent mask excludes every worker");
    for (l, &keep) in agent_logits.iter_mut().zip(mask) {
        if !keep {
            *l = f32::NEG_INFINITY;
        }
    }
}

// ---- 4. raw transcript (mirrors mini.py format_transcript) -------------------
/// `"role: content"` joined by newlines — NOT a chat template. Proven decisive
/// (95% vs 11%). [EXEC]
pub fn format_transcript(messages: &[Message]) -> String {
    messages
        .iter()
        .map(|m| format!("{}: {}", m.role, m.content))
        .collect::<Vec<_>>()
        .join("\n")
}

// ---- 6. weight loading (Phase 2b artifact format) ---------------------------
// The trained router is published not as model_iter_60.npy but as a structured
// safetensors set (HF dataset .../trinity-coordinator-adapted-qwen3-0.6b):
// `router_head.safetensors` (F32 [10,1024], key `trinity_router_head`) plus 9
// per-matrix `checkpoints/*` files carrying svd.U/S/V + svf.scale_offsets. This
// loads the head; the SVF components feed the offline svf-apply tool (2b).

/// Load the 10240-float router head (row-major [10,1024]) from
/// `router_head.safetensors`. [EXEC: real published artifact]
pub fn load_router_head(path: &std::path::Path) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let st = safetensors::SafeTensors::deserialize(&bytes).map_err(|e| e.to_string())?;
    let t = st
        .tensor("trinity_router_head")
        .map_err(|e| format!("tensor `trinity_router_head`: {e}"))?;
    if t.dtype() != safetensors::Dtype::F32 {
        return Err(format!("head must be F32, got {:?}", t.dtype()));
    }
    if t.shape() != [HEAD_ROWS, HIDDEN] {
        return Err(format!("head shape {:?}, expected [{HEAD_ROWS}, {HIDDEN}]", t.shape()));
    }
    let data = t.data();
    if data.len() != HEAD_LEN * 4 {
        return Err(format!("head has {} bytes, expected {}", data.len(), HEAD_LEN * 4));
    }
    Ok(data
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

/// A SVF-already-applied (adapted) weight matrix, in torch layout `[out, in]`,
/// row-major f32. The published checkpoints store the FINAL patched matrix (not
/// offsets), so serving loads these directly — no SVD on the hot path.
#[derive(Clone, Debug)]
pub struct AdaptedMatrix {
    pub rows: usize, // torch out_features
    pub cols: usize, // torch in_features
    pub data: Vec<f32>, // row-major [rows, cols]
}

/// Widen IEEE bf16 (the top 16 bits of f32) little-endian bytes to f32.
fn bf16_le_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
        .collect()
}

/// Load one adapted matrix from a published `checkpoints/*.kernel.safetensors`.
/// The file holds ONE BF16 tensor; this widens to f32 and, when `transpose` is
/// set, converts the Nx/Bumblebee `kernel` layout `[in, out]` (= Wᵀ) into torch
/// `[out, in]` = `(torch_rows, torch_cols)`.
///
/// `transpose` is EXPLICIT, not inferred from shape: square matrices (k/v_proj,
/// [1024,1024]) need transposing too (Wᵀ ≠ W unless symmetric), and shape
/// inference silently skipped them. The 7 layer-26 linears use `transpose=true`;
/// embed/lm_head (`[vocab, hidden]`, identical in both layouts) use `false`. [EXEC]
pub fn load_adapted_matrix(
    path: &std::path::Path,
    tensor_key: &str,
    torch_rows: usize,
    torch_cols: usize,
    transpose: bool,
) -> Result<AdaptedMatrix, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let st = safetensors::SafeTensors::deserialize(&bytes).map_err(|e| e.to_string())?;
    let t = st.tensor(tensor_key).map_err(|e| format!("tensor `{tensor_key}`: {e}"))?;
    let flat = match t.dtype() {
        safetensors::Dtype::BF16 => bf16_le_to_f32(t.data()),
        safetensors::Dtype::F32 => t
            .data()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        other => return Err(format!("unsupported dtype {other:?}")),
    };
    let sh = t.shape();
    if sh.len() != 2 {
        return Err(format!("expected 2-D tensor, got shape {sh:?}"));
    }
    let (fr, fc) = (sh[0], sh[1]);
    if flat.len() != fr * fc {
        return Err(format!("data len {} != {fr}*{fc}", flat.len()));
    }

    let data = if transpose {
        // file is Wᵀ = [in, out] = [torch_cols, torch_rows]; recover W[o][i]=file[i][o]
        if (fr, fc) != (torch_cols, torch_rows) {
            return Err(format!(
                "transpose: file shape [{fr},{fc}] != expected [{torch_cols},{torch_rows}] (= [in,out])"
            ));
        }
        let mut out = vec![0.0f32; torch_rows * torch_cols];
        for o in 0..torch_rows {
            for i in 0..torch_cols {
                out[o * torch_cols + i] = flat[i * fc + o];
            }
        }
        out
    } else {
        if (fr, fc) != (torch_rows, torch_cols) {
            return Err(format!(
                "no-transpose: file shape [{fr},{fc}] != expected [{torch_rows},{torch_cols}]"
            ));
        }
        flat
    };
    Ok(AdaptedMatrix { rows: torch_rows, cols: torch_cols, data })
}

/// Like [`load_adapted_matrix`] but for the published per-matrix checkpoint files,
/// which each hold exactly ONE tensor under an Nx artifact key — auto-detects it.
pub fn load_adapted_matrix_single(
    path: &std::path::Path,
    torch_rows: usize,
    torch_cols: usize,
    transpose: bool,
) -> Result<AdaptedMatrix, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let st = safetensors::SafeTensors::deserialize(&bytes).map_err(|e| e.to_string())?;
    let names: Vec<String> = st.names().into_iter().map(|s| s.to_string()).collect();
    if names.len() != 1 {
        return Err(format!("expected 1 tensor in {}, found {}", path.display(), names.len()));
    }
    drop(st);
    load_adapted_matrix(path, &names[0], torch_rows, torch_cols, transpose)
}

// ---- 5. the backbone seam (real Qwen3 forward is Phase 2b) -------------------
/// Produces the penultimate-token hidden state (len `HIDDEN`) from a raw
/// transcript. Implemented by the candle/tch backbone once the checkpoint is
/// present; a MockBackbone drives the tests today.
///
/// Fallible: a real forward can fail (I/O, device, dtype, empty input, bad
/// shape). (Phase 2b may enrich the Ok type with token_ids/hidden_pos for the
/// tokenizer/hidden golden layers; the Vec<f32> is the minimum the head needs.)
pub trait Backbone {
    fn penultimate_hidden(&self, text: &str) -> Result<Vec<f32>, String>;
}

/// FuguRouter = Backbone (Qwen3 + offline-applied SVF) + bias-free head.
pub struct FuguRouter<B: Backbone> {
    backbone: B,
    head: Vec<f32>,
    rng_state: u64,
}

impl<B: Backbone> FuguRouter<B> {
    /// `head` is the 10240-float head (e.g. from [`split_vector`] or a trained
    /// head-only vector). `seed` drives softmax sampling (training behavior).
    pub fn new(backbone: B, head: Vec<f32>, seed: u64) -> Self {
        assert_eq!(head.len(), HEAD_LEN, "head must be {HEAD_LEN} floats");
        // xorshift64 is stuck at 0 if its state is ever 0; guarantee nonzero even
        // when `seed` happens to equal the mixing constant.
        let s = seed ^ 0x2545_F491_4F6C_DD1D;
        FuguRouter {
            backbone,
            head,
            rng_state: if s == 0 { 0x9E37_79B9_7F4A_7C15 } else { s },
        }
    }

    fn pick(&mut self, logits: &[f32], sample: bool) -> usize {
        if sample {
            sample_index(logits, &mut self.rng_state)
        } else {
            argmax(logits)
        }
    }
}

impl<B: Backbone> Router for FuguRouter<B> {
    fn route(&mut self, messages: &[Message], sample: bool, agent_mask: Option<&[bool]>) -> Result<RouteDecision, String> {
        let text = format_transcript(messages);
        let hidden = self.backbone.penultimate_hidden(&text)?;
        if hidden.len() != HIDDEN {
            return Err(format!("backbone returned {} hidden dims, expected {HIDDEN}", hidden.len()));
        }
        let logits = route_logits(&self.head, &hidden);
        let (mut agent_logits, role_logits) = split_logits(&logits);
        if let Some(mask) = agent_mask {
            apply_agent_mask(&mut agent_logits, mask);
        }
        let agent_id = self.pick(&agent_logits, sample);
        let role_id = self.pick(&role_logits, sample);
        Ok(RouteDecision {
            agent_id,
            role_id,
            role_name: Role::from_id(role_id),
            agent_logits,
            role_logits,
        })
    }
}

// xorshift64 + softmax inverse-CDF sampling. NOTE: this is deterministic given
// the seed but does NOT reproduce NumPy's Generator stream, so sampled routing
// won't be bit-identical to Python. The headline 95%/100% fixture uses argmax
// (sample=false), which is exact; sampling is only used at serve time.
fn next_u64(state: &mut u64) -> u64 {
    if *state == 0 {
        *state = 0x9E37_79B9_7F4A_7C15; // xorshift64 is stuck at 0; never let it be
    }
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn sample_index(logits: &[f32], state: &mut u64) -> usize {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f64> = logits.iter().map(|&l| ((l - max) as f64).exp()).collect();
    let sum: f64 = exps.iter().sum();
    let r = (next_u64(state) as f64 / u64::MAX as f64) * sum;
    let mut acc = 0.0;
    for (i, &e) in exps.iter().enumerate() {
        acc += e;
        if r <= acc {
            return i;
        }
    }
    logits.len() - 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_vector_boundaries() {
        let v = vec![0.0f64; VEC_LEN];
        let p = split_vector(&v).unwrap();
        assert_eq!(p.svf_offsets.len(), SVF_LEN);
        assert_eq!(p.head.len(), HEAD_LEN);
        assert!(split_vector(&vec![0.0; 100]).is_err());
    }

    // SVF reconstruction cross-checked against a NumPy golden (5x4, computed with
    // the exact torch-equivalent formula). See scripts: the same numbers come out
    // of `np.linalg.svd` + the energy-preserving renorm.
    #[test]
    fn svf_matches_numpy_golden() {
        #[rustfmt::skip]
        let w_flat = [1.6905, -0.4659, 0.0328, 0.4075, -0.7889, 0.0021, -0.0009, -1.7547,
                      1.0177, 0.6005, -0.6254, -0.1715, 0.5053, -0.2614, -0.2427, -1.4532,
                      0.5546, 0.1239, 0.2745, -1.5265];
        let off = [0.1, -0.2, 0.05, 0.0];
        #[rustfmt::skip]
        let expected = [1.404561, -0.480206, 0.085809, 0.517371, -0.713109, 0.000536,
                        -0.014187, -1.989572, 0.820872, 0.655383, -0.637257, -0.15405,
                        0.355918, -0.262225, -0.227184, -1.60446, 0.40925, 0.130636,
                        0.299993, -1.68725];
        let w = DMatrix::from_row_slice(5, 4, &w_flat);
        let new_w = svf_reconstruct(&w, &off).unwrap();
        for r in 0..5 {
            for c in 0..4 {
                let got = new_w[(r, c)];
                let exp = expected[r * 4 + c];
                assert!((got - exp).abs() < 1e-4, "({r},{c}) got {got} want {exp}");
            }
        }
    }

    #[test]
    fn svf_zero_offsets_is_identity() {
        let w = DMatrix::from_row_slice(3, 3, &[2.0, 0.1, -1.0, 0.3, 1.5, 0.2, -0.4, 0.6, 0.9]);
        let new_w = svf_reconstruct(&w, &[0.0, 0.0, 0.0]).unwrap();
        for r in 0..3 {
            for c in 0..3 {
                assert!((new_w[(r, c)] - w[(r, c)]).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn svf_preserves_energy() {
        let w = DMatrix::from_row_slice(4, 3, &[1.0, 2.0, 0.5, -1.0, 0.3, 2.1, 0.7, -0.8, 1.2, 0.1, 0.9, -0.4]);
        let orig_energy: f64 = w.clone().svd(false, false).singular_values.iter().sum();
        let new_w = svf_reconstruct(&w, &[0.4, -0.3, 0.2]).unwrap();
        let new_energy: f64 = new_w.svd(false, false).singular_values.iter().sum();
        assert!((orig_energy - new_energy).abs() < 1e-6);
    }

    #[test]
    fn head_logits_and_split() {
        // head row 3 strongly positive; hidden all ones -> agent argmax = 3
        let mut head = vec![0.0f32; HEAD_LEN];
        for i in 0..HIDDEN {
            head[3 * HIDDEN + i] = 1.0; // agent 3
            head[(N_AGENTS + 2) * HIDDEN + i] = 1.0; // role 2 (Verifier)
        }
        let hidden = vec![1.0f32; HIDDEN];
        let logits = route_logits(&head, &hidden);
        let (agent, role) = split_logits(&logits);
        assert_eq!(agent.len(), 7);
        assert_eq!(role.len(), 3);
        assert_eq!(argmax(&agent), 3);
        assert_eq!(argmax(&role), 2);
    }

    #[test]
    fn agent_mask_excludes_workers() {
        let mut agent = vec![5.0, 9.0, 1.0, 2.0, 3.0, 4.0, 0.0]; // argmax would be 1
        let mask = [true, false, true, true, true, true, true]; // exclude agent 1
        apply_agent_mask(&mut agent, &mask);
        assert_eq!(argmax(&agent), 0); // next best
        assert_eq!(agent[1], f32::NEG_INFINITY);
    }

    #[test]
    fn transcript_is_raw_not_chat_template() {
        let msgs = [Message::system("you route"), Message::user("solve x")];
        assert_eq!(format_transcript(&msgs), "system: you route\nuser: solve x");
    }

    struct MockBackbone {
        hidden: Vec<f32>,
    }
    impl Backbone for MockBackbone {
        fn penultimate_hidden(&self, _text: &str) -> Result<Vec<f32>, String> {
            Ok(self.hidden.clone())
        }
    }

    #[test]
    fn router_routes_via_head_argmax() {
        let mut head = vec![0.0f32; HEAD_LEN];
        for i in 0..HIDDEN {
            head[5 * HIDDEN + i] = 1.0; // agent 5
            head[(N_AGENTS) * HIDDEN + i] = 1.0; // role 0 (Worker)
        }
        let backbone = MockBackbone { hidden: vec![1.0; HIDDEN] };
        let mut router = FuguRouter::new(backbone, head, 0);
        let d = router.route(&[Message::user("q")], false, None).unwrap();
        assert_eq!(d.agent_id, 5);
        assert_eq!(d.role_id, 0);
        assert_eq!(d.role_name, Role::Worker);
    }

    #[test]
    fn router_sampling_is_deterministic_given_seed() {
        let head = vec![0.01f32; HEAD_LEN]; // near-flat -> sampling actually varies
        let backbone = MockBackbone { hidden: vec![1.0; HIDDEN] };
        let mut a = FuguRouter::new(MockBackbone { hidden: vec![1.0; HIDDEN] }, head.clone(), 42);
        let mut b = FuguRouter::new(backbone, head, 42);
        let da = a.route(&[Message::user("q")], true, None).unwrap();
        let db = b.route(&[Message::user("q")], true, None).unwrap();
        assert_eq!(da.agent_id, db.agent_id); // same seed -> same pick
        assert_eq!(da.role_id, db.role_id);
    }

    #[test]
    fn router_propagates_backbone_error() {
        struct FailBackbone;
        impl Backbone for FailBackbone {
            fn penultimate_hidden(&self, _t: &str) -> Result<Vec<f32>, String> {
                Err("device OOM".to_string())
            }
        }
        let mut router = FuguRouter::new(FailBackbone, vec![0.0; HEAD_LEN], 0);
        let err = router.route(&[Message::user("q")], false, None).unwrap_err();
        assert!(err.contains("device OOM"));
    }

    #[test]
    fn router_rejects_wrong_hidden_len() {
        let mut router = FuguRouter::new(MockBackbone { hidden: vec![1.0; 16] }, vec![0.0; HEAD_LEN], 0);
        assert!(router.route(&[Message::user("q")], false, None).is_err());
    }

    #[test]
    fn svf_rejects_non_finite() {
        let w = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 1.0]);
        assert!(svf_reconstruct(&w, &[f64::NAN, 0.0]).is_err());
        let wbad = DMatrix::from_row_slice(2, 2, &[f64::INFINITY, 0.0, 0.0, 1.0]);
        assert!(svf_reconstruct(&wbad, &[0.0, 0.0]).is_err());
    }

    #[test]
    fn svf_zero_matrix_returns_zero() {
        let w = DMatrix::from_row_slice(2, 2, &[0.0, 0.0, 0.0, 0.0]);
        let out = svf_reconstruct(&w, &[0.5, -0.5]).unwrap();
        assert!(out.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn svf_degenerate_offsets_error() {
        // offset = -1 makes a singular value's scaled energy 0; on a rank-1-ish
        // matrix that can drive Σ(S·scale) to ~0 -> must error, not emit NaN
        let w = DMatrix::from_row_slice(2, 2, &[3.0, 0.0, 0.0, 0.0]); // single nonzero sv
        assert!(svf_reconstruct(&w, &[-1.0, 0.0]).is_err());
    }

    #[test]
    fn svf_keys_sum_to_offset_len() {
        let total: usize = SVF_KEYS.iter().map(|(_, r, c)| r.min(c)).sum();
        assert_eq!(total, SVF_LEN, "9 matrices x min-dim must equal {SVF_LEN}");
    }

    #[test]
    fn argmax_first_max_on_tie() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1); // np.argmax: first max
    }

    #[test]
    #[should_panic]
    fn mask_wrong_length_panics() {
        let mut agent = vec![1.0; N_AGENTS];
        apply_agent_mask(&mut agent, &[true, false]); // too short
    }

    #[test]
    fn xorshift_survives_zero_seeding() {
        // seed chosen so seed ^ const == 0 (the worst case); must still vary
        let head = vec![0.01f32; HEAD_LEN];
        let mut r = FuguRouter::new(MockBackbone { hidden: vec![1.0; HIDDEN] }, head, 0x2545_F491_4F6C_DD1D);
        // two samples shouldn't both be a stuck value; just assert it runs + routes
        let _ = r.route(&[Message::user("q")], true, None).unwrap();
        let _ = r.route(&[Message::user("q")], true, None).unwrap();
    }
}
