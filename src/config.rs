use serde::{Deserialize, Serialize};
use std::collections::HashMap;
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
    /// Operating systems this checkpoint can run on; empty means every one.
    pub platforms: Vec<String>,
    /// Runtime that loads this checkpoint; empty means the platform default.
    pub backend: String,
    /// Hugging Face repo for non-bridge backends that download files directly.
    pub repo: String,
    /// Files a non-bridge backend needs, relative to the repository root.
    pub files: Vec<String>,
    /// SHA-256 of each `files` entry, keyed by its path in the repository.
    pub checksums: HashMap<String, String>,
}

/// Registry name for the OS this build runs on.
pub fn current_platform() -> &'static str {
    if cfg!(target_os = "macos") {
        "macos"
    } else if cfg!(target_os = "windows") {
        "windows"
    } else {
        "linux"
    }
}

fn runs_here(entry: &ModelEntry) -> bool {
    entry.platforms.is_empty()
        || entry
            .platforms
            .iter()
            .any(|name| name == current_platform())
}

/// Default checkpoint for a fresh install on every platform.
pub fn default_model() -> &'static str {
    "CohereLabs/cohere-transcribe-2.0"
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
    entries.retain(runs_here);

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
    entries.retain(runs_here);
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
        Self {
            deepgram: true,
            openai: true,
        }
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
    /// No pre-warming by default: nothing is loaded until a request arrives.
    /// The other modes are opt-in for people who would rather hide the load time.
    fn default() -> Self {
        Self {
            mode: "none".to_string(),
            target: String::new(),
            query: String::new(),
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
    pub check_updates: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model: default_model().to_string(),
            port: 8477,
            idle_secs: 300,
            transcript_mode: "clean".to_string(),
            language: String::new(),
            api: ApiConfig::default(),
            warm: WarmConfig::default(),
            start_on_launch: true,
            check_updates: true,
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

pub fn anarlog_installed() -> bool {
    if cfg!(target_os = "macos") {
        std::path::Path::new("/Applications/Anarlog.app").exists()
    } else {
        which("anarlog")
    }
}

fn which(program: &str) -> bool {
    std::env::var_os("PATH")
        .map(|paths| std::env::split_paths(&paths).any(|dir| dir.join(program).exists()))
        .unwrap_or(false)
}

/// Accepts `CohereLabs/cohere-transcribe-2.0`, `https://huggingface.co/...`,
/// `hf.co/...`, or a local directory.
pub fn normalize_model(input: &str) -> String {
    let mut value = input.trim().to_string();
    for prefix in [
        "https://huggingface.co/",
        "http://huggingface.co/",
        "https://www.huggingface.co/",
        "huggingface.co/",
        "www.huggingface.co/",
        "https://hf.co/",
        "http://hf.co/",
        "hf.co/",
    ] {
        if let Some(rest) = value.strip_prefix(prefix) {
            value = rest.to_string();
            break;
        }
    }
    for marker in ["/tree/", "/blob/", "/resolve/", "/raw/"] {
        if let Some(index) = value.find(marker) {
            value.truncate(index);
        }
    }
    value.trim_end_matches('/').to_string()
}

fn platform_dir(name: &str) -> PathBuf {
    if cfg!(target_os = "macos") {
        let home = std::env::var("HOME").unwrap_or_default();
        PathBuf::from(format!("{home}/Library/Application Support/{name}"))
    } else if cfg!(target_os = "windows") {
        let base = std::env::var("LOCALAPPDATA")
            .or_else(|_| std::env::var("APPDATA"))
            .unwrap_or_else(|_| {
                format!(
                    "{}/AppData/Local",
                    std::env::var("USERPROFILE").unwrap_or_default()
                )
            });
        PathBuf::from(base).join(name)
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
        // Keep existing model downloads when the app was renamed.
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
        let db = value
            .get("anarlog_db")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let prewarm = value
            .get("prewarm")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let warm = if !db.is_empty() {
            serde_json::json!({ "mode": "sqlite", "target": db, "query": WARM_QUERY_ANARLOG })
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_hugging_face_links() {
        for input in [
            "https://huggingface.co/CohereLabs/cohere-transcribe-2.0",
            "huggingface.co/CohereLabs/cohere-transcribe-2.0/",
            "hf.co/CohereLabs/cohere-transcribe-2.0/tree/main",
            "  CohereLabs/cohere-transcribe-2.0  ",
            "https://huggingface.co/CohereLabs/cohere-transcribe-2.0/blob/main/config.json",
        ] {
            assert_eq!(
                normalize_model(input),
                "CohereLabs/cohere-transcribe-2.0",
                "{input}"
            );
        }
    }

    #[test]
    fn keeps_local_paths_untouched() {
        assert_eq!(
            normalize_model("/Users/me/models/whisper"),
            "/Users/me/models/whisper"
        );
    }

    #[test]
    fn migrates_v1_config() {
        let legacy = serde_json::json!({
            "model": "CohereLabs/cohere-transcribe-2.0",
            "port": 9000,
            "idle_secs": 90,
            "transcript_mode": "verbatim",
            "prewarm": true,
            "anarlog_db": "/tmp/app.db",
            "force_language": "es",
            "start_on_launch": false
        });
        let config: Config = serde_json::from_value(migrate(legacy)).expect("migrated config");
        assert_eq!(config.model, "CohereLabs/cohere-transcribe-2.0");
        assert_eq!(config.port, 9000);
        assert_eq!(config.idle_secs, 90);
        assert_eq!(config.transcript_mode, "verbatim");
        assert_eq!(config.language, "es");
        assert_eq!(config.warm.mode, "sqlite");
        assert_eq!(config.warm.target, "/tmp/app.db");
        assert!(config.warm.query.contains("kind='meeting'"));
        assert!(!config.start_on_launch);
        assert!(config.api.deepgram && config.api.openai);
    }

    #[test]
    fn migrates_prewarm_without_database_to_process_mode() {
        let config: Config = serde_json::from_value(migrate(serde_json::json!({
            "prewarm": true
        })))
        .expect("migrated config");
        assert_eq!(config.warm.mode, "process");
        assert_eq!(config.warm.target, "Anarlog");
    }

    #[test]
    fn validates_bad_input() {
        let mut config = Config::default();
        config.model.clear();
        assert!(config.validate().is_err());

        let config = Config {
            port: 80,
            ..Config::default()
        };
        assert!(config.validate().is_err());

        let config = Config {
            api: ApiConfig {
                deepgram: false,
                openai: false,
            },
            ..Config::default()
        };
        assert!(config.validate().is_err());

        let config = Config {
            warm: WarmConfig {
                mode: "sqlite".into(),
                ..WarmConfig::default()
            },
            ..Config::default()
        };
        assert!(config.validate().is_err());

        assert!(Config::default().validate().is_ok());
    }

    #[test]
    fn default_model_is_the_same_everywhere() {
        assert_eq!(default_model(), "CohereLabs/cohere-transcribe-2.0");
    }

    #[test]
    fn registry_has_unique_ids() {
        let entries = registry();
        assert!(entries.len() >= 5);
        let mut ids: Vec<_> = entries.iter().map(|entry| entry.id.clone()).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), entries.len(), "duplicate ids in models.json");
        assert!(entries.iter().all(|entry| !entry.family.is_empty()));
    }

    #[test]
    fn platform_filter_keeps_the_current_os_only() {
        let windows_only = ModelEntry {
            platforms: vec!["windows".to_string()],
            ..Default::default()
        };
        let everywhere = ModelEntry::default();
        assert_eq!(runs_here(&windows_only), current_platform() == "windows");
        assert!(runs_here(&everywhere));
    }

    #[test]
    fn bundled_registry_lists_only_models_that_run_here() {
        let entries = registry();
        assert!(entries.iter().all(|entry| entry.platforms.is_empty()
            || entry
                .platforms
                .iter()
                .any(|name| name == current_platform())));
        assert!(entries.iter().all(|entry| entry.platforms.len() != 1
            || entry.platforms[0] != "windows"
            || current_platform() == "windows"));
        assert!(!entries
            .iter()
            .any(|entry| entry.platforms == vec!["windows".to_string()]));
        assert!(entries.iter().any(|entry| entry.id == default_model()));
    }

    #[test]
    fn tinyasr_entries_have_a_repo_and_checksums_for_every_file() {
        let entries = registry();
        let tinyasr: Vec<_> = entries
            .iter()
            .filter(|entry| entry.backend == "tinyasr")
            .collect();
        assert!(!tinyasr.is_empty());
        for entry in tinyasr {
            assert!(!entry.repo.is_empty(), "{} has no repo", entry.id);
            assert!(!entry.files.is_empty(), "{} has no files", entry.id);
            for file in &entry.files {
                let checksum = entry
                    .checksums
                    .get(file)
                    .unwrap_or_else(|| panic!("{} has no checksum for {file}", entry.id));
                assert_eq!(checksum.len(), 64, "{} checksum is not sha256", entry.id);
                assert!(checksum.chars().all(|c| c.is_ascii_hexdigit()));
            }
        }
    }
}
