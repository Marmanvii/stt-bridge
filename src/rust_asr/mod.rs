//! Native Rust ASR backends and loopback HTTP server.

pub mod audio;
pub mod diarize;
pub mod engine;
pub mod models;
pub mod server;
pub mod types;

pub use models::{download, entry, is_cached, model_dir, remove, runtime_path};
