//! Native TinyASR engine backend.
//!
//! TinyASR is a small Rust speech recognizer with its own model packs. This
//! module keeps its storage, recognition and HTTP server inside `stt-bridge`
//! so Tenca and the desktop app can select it through the model registry
//! without a Python environment or a separate executable.

pub mod audio;
pub mod engine;
pub mod models;
pub mod server;

pub use models::{download, entry, is_cached, model_dir, remove, runtime_path};
