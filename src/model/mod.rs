//! Model inference abstraction layer.
//!
//! Provides a trait-based interface for router model inference, allowing
//! different backends (local candle, remote server, mock for testing).

pub mod candle;
pub mod generation;
pub mod inference;
pub mod npy;
pub mod remote;
pub mod safetensors;
pub mod svf;

pub use candle::CandleQwen3Engine;
pub use generation::LocalQwen3Generator;
pub use inference::{HiddenState, InferenceEngine, MockInferenceEngine};
pub use remote::RemoteInferenceClient;
pub use svf::SvfWeights;
