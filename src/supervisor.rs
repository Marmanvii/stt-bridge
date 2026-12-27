use crate::config::{data_dir, Config, ModelEntry};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub enum Cmd {
    Start(Config),
    Stop,
    Restart(Config),
    Shutdown,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DownloadProgress {
    pub downloaded: u64,
    pub total: u64,
    #[serde(default)]
    pub file: String,
}

#[derive(Clone, Default)]
pub struct Status {
    pub running: bool,
    pub loaded: bool,
    pub idle_secs: Option<f64>,
    pub phase: String,
    pub error: Option<String>,
    pub capabilities: Option<String>,
    pub download: Option<DownloadProgress>,
    pub log: Vec<String>,
}

pub struct Supervisor {
    tx: Sender<Cmd>,
    status: Arc<Mutex<Status>>,
    worker: Option<std::thread::JoinHandle<()>>,
    abort: Arc<AtomicBool>,
}

impl Supervisor {
    pub fn new() -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<Cmd>();
        let status = Arc::new(Mutex::new(Status {
            phase: "Starting…".to_string(),
            ..Default::default()
        }));
        let abort = Arc::new(AtomicBool::new(false));
        let worker = std::thread::spawn({
            let status = status.clone();
            let abort = abort.clone();
            move || Worker::new(rx, status, abort).run()
        });
        Self {
            tx,
            status,
            worker: Some(worker),
            abort,
        }
    }

    pub fn status(&self) -> Status {
        self.status.lock().map(|s| s.clone()).unwrap_or_default()
    }

    pub fn send(&self, cmd: Cmd) {
        let _ = self.tx.send(cmd);
    }

    pub fn shutdown(&mut self) {
        self.abort.store(true, Ordering::Relaxed);
        let _ = self.tx.send(Cmd::Shutdown);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl Default for Supervisor {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Supervisor {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct Worker {
    rx: Receiver<Cmd>,
    status: Arc<Mutex<Status>>,
    tinyasr: Option<crate::tinyasr::server::RunningServer>,
    rust_asr: Option<crate::rust_asr::server::RunningServer>,
    config: Option<Config>,
    abort: Arc<AtomicBool>,
}

impl Worker {
    fn new(rx: Receiver<Cmd>, status: Arc<Mutex<Status>>, abort: Arc<AtomicBool>) -> Self {
        Self {
            rx,
            status,
            tinyasr: None,
            rust_asr: None,
            config: None,
            abort,
        }
    }

    fn mutate(&self, f: impl FnOnce(&mut Status)) {
        if let Ok(mut guard) = self.status.lock() {
            f(&mut guard);
        }
    }

    fn push_log(&self, line: String) {
        let path = data_dir().join("bridge.log");
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
        {
            let _ = writeln!(file, "{line}");
        }
        self.mutate(|status| {
            status.log.push(line);
            if status.log.len() > 400 {
                let excess = status.log.len() - 400;
                status.log.drain(0..excess);
            }
        });
    }

    fn set_phase(&self, phase: impl Into<String>) {
        let phase = phase.into();
        self.mutate(|status| status.phase = phase);
    }

    fn run(mut self) {
        loop {
            match self.rx.recv_timeout(Duration::from_millis(1500)) {
                Ok(Cmd::Start(config)) => self.start(config),
                Ok(Cmd::Restart(config)) => {
                    self.stop();
                    self.start(config);
                }
                Ok(Cmd::Stop) => self.stop(),
                Ok(Cmd::Shutdown) => {
                    self.stop();
                    return;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => self.poll_health(),
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    self.stop();
                    return;
                }
            }
        }
    }

    fn start(&mut self, config: Config) {
        self.abort.store(false, Ordering::Relaxed);
        self.stop();
        self.config = Some(config.clone());
        self.mutate(|status| {
            status.error = None;
            status.running = false;
            status.loaded = false;
            status.download = None;
        });

        if let Some(entry) = crate::rust_asr::entry(&config.model) {
            self.start_rust_asr(config, entry);
            return;
        }
        if let Some(entry) = crate::tinyasr::entry(&config.model) {
            self.start_tinyasr(config, entry);
            return;
        }
        self.set_error(&format!("Unknown backend for {}", config.model));
    }

    fn start_rust_asr(&mut self, config: Config, entry: ModelEntry) {
        if let Err(err) =
            self.prepare_entry(&entry, crate::rust_asr::is_cached, |entry, progress| {
                crate::rust_asr::download(entry, progress)
            })
        {
            if self.abort.load(Ordering::Relaxed) || err.to_string().contains("cancelled") {
                self.set_phase("Stopped");
            } else {
                self.set_error(&format!("setup failed: {err:#}"));
            }
            return;
        }
        let dir = data_dir();
        record_model(&dir, &config.model);
        append_line(&dir.join("models-ready.txt"), &config.model);
        self.set_phase("Starting native Rust engine…");
        match crate::rust_asr::server::RunningServer::start(config.clone(), entry) {
            Ok(server) => {
                self.push_log(format!(
                    "started native Rust ASR engine for {}",
                    config.model
                ));
                self.rust_asr = Some(server);
                self.mutate(|status| status.running = true);
            }
            Err(err) => self.set_error(&format!("could not start engine: {err:#}")),
        }
    }

    fn start_tinyasr(&mut self, config: Config, entry: ModelEntry) {
        if let Err(err) =
            self.prepare_entry(&entry, crate::tinyasr::is_cached, |entry, progress| {
                crate::tinyasr::download(entry, progress)
            })
        {
            if self.abort.load(Ordering::Relaxed) || err.to_string().contains("cancelled") {
                self.set_phase("Stopped");
            } else {
                self.set_error(&format!("setup failed: {err:#}"));
            }
            return;
        }
        let dir = data_dir();
        record_model(&dir, &config.model);
        append_line(&dir.join("models-ready.txt"), &config.model);
        self.set_phase("Starting native TinyASR engine…");
        match crate::tinyasr::server::RunningServer::start(config.clone(), entry) {
            Ok(server) => {
                self.push_log(format!(
                    "started native TinyASR engine for {}",
                    config.model
                ));
                self.tinyasr = Some(server);
                self.mutate(|status| status.running = true);
            }
            Err(err) => self.set_error(&format!("could not start engine: {err:#}")),
        }
    }

    /// Downloads model files ahead of time when they are not cached, keeping
    /// `status.download` updated for progress bars.
    fn prepare_entry(
        &mut self,
        entry: &ModelEntry,
        cached: impl FnOnce(&ModelEntry) -> bool,
        download: impl FnOnce(&ModelEntry, &mut dyn FnMut(u64, u64, Option<&str>)) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        if cached(entry) {
            return Ok(());
        }
        self.set_phase("Downloading model…");
        self.push_log(format!("pre-downloading {}", entry.id));
        let status = self.status.clone();
        let result = download(entry, &mut |downloaded, total, file| {
            if let Ok(mut guard) = status.lock() {
                guard.download = Some(DownloadProgress {
                    downloaded,
                    total,
                    file: file.unwrap_or("").to_string(),
                });
            }
        });
        self.mutate(|status| status.download = None);
        if result.is_ok() && self.abort.load(Ordering::Relaxed) {
            anyhow::bail!("cancelled");
        }
        result
    }

    fn stop(&mut self) {
        if let Some(mut server) = self.tinyasr.take() {
            server.stop();
        }
        if let Some(mut server) = self.rust_asr.take() {
            server.stop();
        }
        self.mutate(|status| {
            status.running = false;
            status.loaded = false;
            status.idle_secs = None;
            status.capabilities = None;
            status.download = None;
        });
        self.set_phase("Stopped");
    }

    fn set_error(&self, message: &str) {
        self.push_log(format!("ERROR {message}"));
        self.mutate(|status| {
            status.error = Some(message.to_string());
            status.running = false;
            status.phase = "Error".to_string();
            status.download = None;
        });
    }

    fn poll_health(&mut self) {
        let Some(config) = self.config.clone() else {
            return;
        };
        if self.tinyasr.is_none() && self.rust_asr.is_none() {
            return;
        }

        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_millis(900)))
            .build()
            .into();
        let url = format!("http://127.0.0.1:{}/health", config.port);
        match agent.get(&url).call() {
            Ok(mut response) => {
                let body = response.body_mut().read_to_string().unwrap_or_default();
                if let Ok(json) = serde_json::from_str::<serde_json::Value>(&body) {
                    let loaded = json["loaded"].as_bool().unwrap_or(false);
                    let idle = json["idle_secs"].as_f64();
                    let capabilities = json["capabilities"].as_object().map(|caps| {
                        ["language", "transcript_mode", "word_timestamps", "hotwords"]
                            .iter()
                            .filter(|key| {
                                caps.get(**key).and_then(|v| v.as_bool()).unwrap_or(false)
                            })
                            .map(|key| key.replace('_', " "))
                            .collect::<Vec<_>>()
                            .join(" · ")
                    });
                    self.mutate(|status| {
                        status.running = true;
                        status.loaded = loaded;
                        status.idle_secs = idle;
                        status.capabilities = capabilities.filter(|caps| !caps.is_empty());
                        status.error = None;
                        status.phase = if loaded {
                            "Running — model in memory".to_string()
                        } else {
                            "Running — weights released".to_string()
                        };
                    });
                }
            }
            Err(_) => {
                self.mutate(|status| {
                    if status.running {
                        status.phase = "Starting native engine…".to_string();
                    }
                });
            }
        }
    }
}

/// Remember which checkpoints this app downloaded, so uninstall can offer to
/// delete them without touching models other tools put in the same cache.
fn record_model(dir: &Path, model: &str) {
    if !model.contains('/') || model.starts_with('.') || Path::new(model).is_absolute() {
        return;
    }
    append_line(&dir.join("models-used.txt"), model);
}

fn append_line(path: &Path, value: &str) {
    let existing = std::fs::read_to_string(path).unwrap_or_default();
    if existing.lines().any(|line| line == value) {
        return;
    }
    let mut text = existing;
    if !text.is_empty() && !text.ends_with('\n') {
        text.push('\n');
    }
    text.push_str(value);
    text.push('\n');
    let _ = std::fs::write(path, text);
}

pub fn log_path() -> PathBuf {
    data_dir().join("bridge.log")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recorded_models_are_deduplicated() {
        let dir =
            std::env::temp_dir().join(format!("sttb-rec-{}-models-used.txt", std::process::id()));
        let _ = std::fs::remove_file(&dir);
        append_line(&dir, "CohereLabs/cohere-transcribe-2.0");
        append_line(&dir, "CohereLabs/cohere-transcribe-2.0");
        assert_eq!(
            std::fs::read_to_string(&dir).unwrap(),
            "CohereLabs/cohere-transcribe-2.0\n"
        );
        let _ = std::fs::remove_file(&dir);
    }
}
