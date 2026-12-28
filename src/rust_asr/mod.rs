//! Native Rust ASR backends and loopback HTTP server.

pub mod audio;
pub mod diarize;
pub mod engine;
pub mod models;
pub mod server;
pub mod types;

pub use models::{download, entry, is_cached, model_dir, remove, runtime_path};

use std::sync::{Mutex, OnceLock};

fn execution_config(
    environment: &parakeet_rs::ort::environment::Environment,
) -> parakeet_rs::ExecutionConfig {
    parakeet_rs::ExecutionConfig::new().with_environment(environment.clone())
}

pub(super) fn ort_execution_config() -> Result<parakeet_rs::ExecutionConfig, String> {
    static ENVIRONMENT: OnceLock<parakeet_rs::ort::environment::Environment> = OnceLock::new();
    static INIT: Mutex<()> = Mutex::new(());

    if let Some(environment) = ENVIRONMENT.get() {
        return Ok(execution_config(environment));
    }
    let _guard = INIT.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(environment) = ENVIRONMENT.get() {
        return Ok(execution_config(environment));
    }
    let environment = parakeet_rs::ort::init()
        .build()
        .map_err(|err| format!("could not initialize ONNX Runtime: {err}"))?;
    let config = execution_config(&environment);
    let _ = ENVIRONMENT.set(environment);
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::ort_execution_config;

    #[test]
    fn builds_onnx_execution_config_with_environment() {
        let first = ort_execution_config().expect("ONNX Runtime environment");
        let second = ort_execution_config().expect("shared ONNX Runtime environment");
        assert!(first.environment.is_some());
        assert!(second.environment.is_some());
    }
}
