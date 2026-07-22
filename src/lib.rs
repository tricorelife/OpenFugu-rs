//! # FuguFork — Rust rewrite of OpenFugu
//!
//! An open-source LLM orchestration engine inspired by Sakana AI's Fugu/TRINITY.
//!
//! ## Architecture
//!
//! ```text
//! User Query
//!     │
//!     ▼
//! ┌──────────────────────────────┐
//! │  TRINITY Router (~0.6B)      │
//! │  Qwen3-0.6B backbone         │
//! │  + SVF singular-value tuning │
//! │  + Linear head (19.5K params)│
//! └──────────┬───────────────────┘
//!            │ hidden state h ∈ ℝ¹⁰²⁴
//!            ▼
//!       softmax(W_head · h)
//!            │
//!     ┌──────┼──────┬──────┬──────┬──────┬──────┐
//!     ▼      ▼      ▼      ▼      ▼      ▼      ▼
//!   GPT-5  Claude  Gemini  ...  (best worker chosen)
//! ```
//!
//! The router model NEVER answers directly. It only selects which worker model
//! should handle the query, based on the penultimate token's hidden state.

pub mod artifacts;
pub mod conductor;
pub mod config;
pub mod error;
pub mod format;
pub mod model;
pub mod prompts;
pub mod router;
pub mod server;
pub mod train;
pub mod types;
pub mod ultra;
pub mod verification;
pub mod workers;

pub use config::AppConfig;
pub use error::{FuguError, Result};
pub use router::TrinityRouter;
pub use server::{create_app, create_app_with_config};
pub use types::*;
pub use workers::WorkerPool;
