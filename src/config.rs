use serde::{Deserialize, Serialize};
use std::path::PathBuf;

const BUNDLED_REGISTRY: &str = include_str!("../assets/models.json");

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelEntry {
    pub id: String,
    pub label: String,
    pub family: String,
    pub size: String,
    pub languages: Vec<String>,
    pub tags: Vec<String>,
    pub note: String,
}

#[derive(Deserialize)]
struct Registry {
    models: Vec<ModelEntry>,
}

/// Bundled registry, extended (and overridable per id) by
/// `<support dir>/models.json`.
pub fn registry() -> Vec<ModelEntry> {
    let mut entries: Vec<ModelEntry> = serde_json::from_str::<Registry>(BUNDLED_REGISTRY)
        .map(|registry| registry.models)
        .unwrap_or_default();

    let user_path = data_dir().join("models.json");
    if let Ok(raw) = std::fs::read_to_string(&user_path) {
        match serde_json::from_str::<Registry>(&raw) {
            Ok(user) => {
                for entry in user.models {
                    match entries.iter_mut().find(|existing| existing.id == entry.id) {
                        Some(existing) => *existing = entry,
                        None => entries.push(entry),
                    }
                }
            }
            Err(err) => eprintln!("models.json ignored ({err})"),
        }
    }
    entries
}

pub const WARM_QUERY_ANARLOG: &str = "SELECT 1 FROM sessions WHERE deleted_at IS NULL \
     AND kind='meeting' AND started_at <> '' AND ended_at = ''";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ApiConfig {
    pub deepgram: bool,
    pub openai: bool,
}

impl Default for ApiConfig {
    fn default() -> Self {
        Self { deepgram: true, openai: true }
    }
}

impl ApiConfig {
    pub fn any(&self) -> bool {
        self.deepgram || self.openai
    }
}

/// When to load the model ahead of the first request.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct WarmConfig {
    /// `none` | `process` | `sqlite`
    pub mode: String,
    /// process names for `process`, database path for `sqlite`
    pub target: String,
    /// optional query for `sqlite`; empty means "written to recently"
    pub query: String,
}

impl Default for WarmConfig {
    fn default() -> Self {
        let db = default_anarlog_db();
        if !db.is_empty() {
            Self {
                mode: "sqlite".to_string(),
                target: db,
                query: WARM_QUERY_ANARLOG.to_string(),
            }
        } else if anarlog_installed() {
            Self {
                mode: "process".to_string(),
                target: "Anarlog".to_string(),
                query: String::new(),
            }
        } else {
            Self { mode: "none".to_string(), target: String::new(), query: String::new() }
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub model: String,
    pub port: u16,
    pub idle_secs: u64,
    pub transcript_mode: String,
    pub language: String,
    pub api: ApiConfig,
    pub warm: WarmConfig,
    pub start_on_launch: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model: "CohereLabs/cohere-transcribe-2.0".to_string(),
            port: 8477,
            idle_secs: 300,
            transcript_mode: "clean".to_string(),
            language: String::new(),
            api: ApiConfig::default(),
            warm: WarmConfig::default(),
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

fn anarlog_installed() -> bool {
    if cfg!(target_os = "macos") {
        std::path::Path::new("/Applications/Anarlog.app").exists()
    } else {
        which("anarlog")
    }
}

fn which(program: &str) -> bool {
    std::env::var_os("PATH")
        .map(|paths| {
            std::env::split_paths(&paths).any(|dir| dir.join(program).exists())
        })
        .unwrap_or(false)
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

/// v1 configs carried `anarlog_db`, `prewarm` and `force_language`; fold them
/// into the `warm` block and the renamed `language` field.
pub fn migrate(raw: serde_json::Value) -> serde_json::Value {
    let mut value = match raw {
        serde_json::Value::Object(map) => map,
        _ => return serde_json::Value::Object(Default::default()),
    };

    if let Some(language) = value.remove("force_language") {
        value.entry("language").or_insert(language);
    }

    if !value.contains_key("warm") {
        let db = value.get("anarlog_db").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let prewarm = value.get("prewarm").and_then(|v| v.as_bool()).unwrap_or(false);
        let warm = if !db.is_empty() {
            serde_json::json!({
                "mode": "sqlite",
                "target": db,
                "query": WARM_QUERY_ANARLOG,
            })
        } else if prewarm {
            serde_json::json!({ "mode": "process", "target": "Anarlog", "query": "" })
        } else {
            serde_json::json!({ "mode": "none", "target": "", "query": "" })
        };
        value.insert("warm".to_string(), warm);
    }
    value.remove("anarlog_db");
    value.remove("prewarm");

    serde_json::Value::Object(value)
}

impl Config {
    pub fn config_path() -> PathBuf {
        data_dir().join("config.json")
    }

    pub fn load() -> Self {
        std::fs::read_to_string(Self::config_path())
            .ok()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
            .map(migrate)
            .and_then(|value| serde_json::from_value(value).ok())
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

    pub fn validate(&self) -> Result<(), String> {
        if self.model.is_empty() {
            return Err("Model is required".to_string());
        }
        if !(1024..=65535).contains(&self.port) {
            return Err("Port must be between 1024 and 65535".to_string());
        }
        if !self.api.any() {
            return Err("Enable at least one API flavor".to_string());
        }
        if !["none", "process", "sqlite"].contains(&self.warm.mode.as_str()) {
            return Err("Warm mode must be none, process or sqlite".to_string());
        }
        if self.warm.mode != "none" && self.warm.target.is_empty() {
            return Err("Warm trigger needs a target".to_string());
        }
        Ok(())
    }
}
