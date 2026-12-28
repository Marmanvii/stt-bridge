//! Native Rust ASR backends and loopback HTTP server.

pub mod audio;
pub mod diarize;
pub mod engine;
pub mod models;
pub mod server;
pub mod types;

pub use models::{download, entry, is_cached, model_dir, remove, runtime_path};

use std::sync::OnceLock;

pub(super) fn ort_execution_config() -> Result<parakeet_rs::ExecutionConfig, String> {
    static ENVIRONMENT: OnceLock<Result<parakeet_rs::ort::environment::Environment, String>> =
        OnceLock::new();
    let environment = ENVIRONMENT
        .get_or_init(|| {
            parakeet_rs::ort::init()
                .build()
                .map_err(|err| format!("could not initialize ONNX Runtime: {err}"))
        })
        .as_ref()
        .map_err(|err| err.to_owned())?
        .clone();
    Ok(parakeet_rs::ExecutionConfig::new().with_environment(environment))
}

#[cfg(test)]
mod tests {
    use super::ort_execution_config;

    #[test]
    fn builds_onnx_execution_config_with_environment() {
        let config = ort_execution_config().expect("ONNX Runtime environment");
        assert!(config.environment.is_some());
    }
}
