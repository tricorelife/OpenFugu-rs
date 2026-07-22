//! Raw format conversion for TRINITY router input.
//!
//! CRITICAL: The router model is EXTREMELY sensitive to input format.
//! Using chat templates causes accuracy to drop from 95% to ~5%.
//! The correct format is raw "role: content\n" strings.

pub mod raw;

pub use raw::format_messages_raw;
