// OpenFugu — Apache-2.0. candle Qwen3-0.6B Backbone for the TRINITY router.
//
// Loads the base Qwen3-0.6B (ModelScope/HF) and OVERRIDES the 8 routing-relevant
// matrices (embed_tokens + layer-26 q/k/v/o/gate/up/down) with the published
// SVF-adapted weights (HF dataset .../trinity-coordinator-adapted-qwen3-0.6b),
// then returns the penultimate-token hidden state — exactly what mini.py's
// `_hidden` produces (`model.model(**ids).last_hidden_state[0, -2, :]`).
//
// lm_head is skipped: embeddings are tied and routing reads only the backbone
// hidden state (the LM head is never run). Everything is loaded as F32 to match
// the reference's float32 forward. A fresh Model is built per call so each query
// gets a clean KV cache (the candle Model's cache-reset is private).

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::qwen3::{Config, Model};
use tokenizers::Tokenizer;

use fugu_core::HIDDEN;
use fugu_router::{load_adapted_matrix_single, Backbone};

/// HF weight key → (adapted checkpoint filename, torch rows, torch cols).
/// The 8 matrices SVF adapts that affect the routing hidden state (lm_head, the
/// 9th, is irrelevant — never run). Names/shapes mirror `fugu_router::SVF_KEYS`.
// (HF key, file, torch_rows, torch_cols, transpose). embed is [vocab,hidden]
// (no transpose); the 7 layer-26 linears are Nx [in,out] = Wᵀ (transpose=true) —
// INCLUDING the square k/v_proj, which shape-inference wrongly skipped.
const ADAPTED: &[(&str, &str, usize, usize, bool)] = &[
    ("model.embed_tokens.weight", "embed.safetensors", 151936, 1024, false),
    ("model.layers.26.self_attn.q_proj.weight", "0002_query.kernel.safetensors", 2048, 1024, true),
    ("model.layers.26.self_attn.k_proj.weight", "key.safetensors", 1024, 1024, true),
    ("model.layers.26.self_attn.v_proj.weight", "value.safetensors", 1024, 1024, true),
    ("model.layers.26.self_attn.o_proj.weight", "output.safetensors", 1024, 2048, true),
    ("model.layers.26.mlp.gate_proj.weight", "gate.safetensors", 3072, 1024, true),
    ("model.layers.26.mlp.up_proj.weight", "intermediate.safetensors", 3072, 1024, true),
    ("model.layers.26.mlp.down_proj.weight", "ffn_output.safetensors", 1024, 3072, true),
];

pub struct Qwen3Backbone {
    vb: VarBuilder<'static>,
    cfg: Config,
    tok: Tokenizer,
    device: Device,
}

impl Qwen3Backbone {
    /// `model_dir` holds config.json / tokenizer.json / model.safetensors (base
    /// Qwen3-0.6B). When `apply_svf` is true, the 8 routing matrices are replaced
    /// by the SVF-adapted weights from `adapted_dir`.
    ///
    /// EMPIRICAL FINDING (verify37, cross-checked against transformers): the
    /// published trained head on the BASE hidden states already reproduces the
    /// 95%/100% headline; applying the published SVF-adapted matrices *drops* it
    /// to ~49%. So `apply_svf` defaults to false for faithful reproduction; the
    /// adapted path is kept for investigation. (Both candle and transformers
    /// agree at 95% base-only and 49% adapted — the discrepancy is in the
    /// artifacts/SVF pairing, not this implementation.)
    pub fn load(model_dir: &Path, adapted_dir: &Path, apply_svf: bool) -> Result<Self, String> {
        let device = Device::Cpu;
        let mut cfg: Config = serde_json::from_slice(
            &std::fs::read(model_dir.join("config.json")).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("config.json: {e}"))?;
        // Router transcripts are tiny (~tens of tokens); cap the RoPE table so the
        // per-call rotary precompute isn't sized for 40960 positions. RoPE values
        // for the positions actually used are unchanged, so this is exact.
        cfg.max_position_embeddings = cfg.max_position_embeddings.min(2048);

        // base weights, cast to F32 (reference runs in float32)
        let base = candle_core::safetensors::load(model_dir.join("model.safetensors"), &device)
            .map_err(|e| format!("load base: {e}"))?;
        let mut map: HashMap<String, Tensor> = HashMap::new();
        for (k, v) in base {
            let t = v.to_dtype(DType::F32).map_err(|e| e.to_string())?;
            map.insert(k, t);
        }

        if apply_svf {
            // override the 8 routing matrices with the adapted (SVF-applied) weights
            for (hf_key, file, rows, cols, transpose) in ADAPTED {
                let m = load_adapted_matrix_single(&adapted_dir.join(file), *rows, *cols, *transpose)?;
                let t = Tensor::from_vec(m.data, (*rows, *cols), &device).map_err(|e| e.to_string())?;
                // the key MUST already exist (a typo would silently leave base weights)
                if map.insert((*hf_key).to_string(), t).is_none() {
                    return Err(format!("adapted key `{hf_key}` not present in base model"));
                }
            }
        }

        let vb = VarBuilder::from_tensors(map, DType::F32, &device);
        let tok = Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|e| format!("tokenizer: {e}"))?;
        Ok(Self { vb, cfg, tok, device })
    }
}

impl Backbone for Qwen3Backbone {
    fn penultimate_hidden(&self, text: &str) -> Result<Vec<f32>, String> {
        let enc = self.tok.encode(text, true).map_err(|e| format!("encode: {e}"))?;
        let ids = enc.get_ids();
        if ids.len() < 2 {
            return Err(format!("transcript tokenized to {} tokens (need >=2)", ids.len()));
        }
        if ids.len() > self.cfg.max_position_embeddings {
            return Err(format!(
                "transcript {} tokens exceeds capped max_position_embeddings {}",
                ids.len(),
                self.cfg.max_position_embeddings
            ));
        }
        let input = Tensor::new(ids, &self.device)
            .and_then(|t| t.unsqueeze(0))
            .map_err(|e| e.to_string())?; // [1, seq]

        // fresh Model => fresh KV cache for this independent query
        let mut model = Model::new(&self.cfg, self.vb.clone()).map_err(|e| e.to_string())?;
        let h = model.forward(&input, 0).map_err(|e| format!("forward: {e}"))?; // [1, seq, hidden]
        let seq = h.dim(1).map_err(|e| e.to_string())?;
        let hidden = h
            .i((0, seq - 2))
            .and_then(|t| t.to_dtype(DType::F32))
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| e.to_string())?;
        if hidden.len() != HIDDEN {
            return Err(format!("hidden len {} != {HIDDEN}", hidden.len()));
        }
        Ok(hidden)
    }
}
