use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Curated models that are known to work through `mlx-audio`'s `load()`.
pub const PRESETS: &[(&str, &str)] = &[
    ("Cohere Transcribe 2.0 — 2.1B (best accuracy)", "CohereLabs/cohere-transcribe-2.0"),
    ("Cohere Transcribe 2.0 Nano — 450M (fast)", "CohereLabs/cohere-transcribe-2.0-nano"),
    ("Qwen3-ASR — 1.7B (MLX 8-bit)", "mlx-community/Qwen3-ASR-1.7B-8bit"),
    ("Parakeet TDT 0.6B v3 (25 EU languages)", "mlx-community/parakeet-tdt-0.6b-v3"),
    ("Whisper Large v3 Turbo", "mlx-community/whisper-large-v3-turbo-asr-fp16"),
];

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub model: String,
    pub port: u16,
    pub idle_secs: u64,
    pub transcript_mode: String,
    pub prewarm: bool,
    pub anarlog_db: String,
    pub force_language: String,
    pub start_on_launch: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model: "CohereLabs/cohere-transcribe-2.0".to_string(),
            port: 8477,
            idle_secs: 300,
            transcript_mode: "clean".to_string(),
            prewarm: true,
            anarlog_db: default_anarlog_db(),
            force_language: String::new(),
            start_on_launch: true,
        }
    }
}

pub fn default_anarlog_db() -> String {
    let home = std::env::var("HOME").unwrap_or_default();
    let path = format!("{home}/Library/Application Support/hyprnote/app.db");
    if std::path::Path::new(&path).exists() {
        path
    } else {
        String::new()
    }
}

/// Accepts `CohereLabs/cohere-transcribe-2.0`, `https://huggingface.co/...`,
/// `hf.co/...`, or a local directory.
pub fn normalize_model(input: &str) -> String {
    let mut value = input.trim().to_string();
    for prefix in [
        "https://huggingface.co/",
        "http://huggingface.co/",
        "https://hf.co/",
        "http://hf.co/",
        "hf.co/",
    ] {
        if let Some(rest) = value.strip_prefix(prefix) {
            value = rest.to_string();
            break;
        }
    }
    for suffix in ["/tree/main", "/resolve/main", "/blob/main"] {
        if let Some(rest) = value.strip_suffix(suffix) {
            value = rest.to_string();
        }
    }
    value.trim_end_matches('/').to_string()
}

fn platform_dir(name: &str) -> PathBuf {
    if cfg!(target_os = "macos") {
        let home = std::env::var("HOME").unwrap_or_default();
        PathBuf::from(format!("{home}/Library/Application Support/{name}"))
    } else {
        let base = std::env::var("XDG_DATA_HOME").unwrap_or_else(|_| {
            format!("{}/.local/share", std::env::var("HOME").unwrap_or_default())
        });
        PathBuf::from(format!("{base}/{name}"))
    }
}

pub fn data_dir() -> PathBuf {
    let dir = platform_dir("STTBridge");
    let legacy = platform_dir("CohereSTT");
    if !dir.exists() && legacy.exists() {
        // Keep the existing venv and model downloads when the app was renamed.
        let _ = std::fs::rename(&legacy, &dir);
    }
    dir
}

impl Config {
    pub fn config_path() -> PathBuf {
        data_dir().join("config.json")
    }

    pub fn load() -> Self {
        std::fs::read_to_string(Self::config_path())
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) -> anyhow::Result<()> {
        let dir = data_dir();
        std::fs::create_dir_all(&dir)?;
        let raw = serde_json::to_string_pretty(self)?;
        std::fs::write(Self::config_path(), raw)?;
        Ok(())
    }

    pub fn endpoint(&self) -> String {
        format!("http://127.0.0.1:{}/v1", self.port)
    }
}
