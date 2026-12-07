use crate::config::{data_dir, Config};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const DEPS: &[&str] = &["mlx-audio", "fastapi", "uvicorn[standard]", "python-multipart"];

pub enum Cmd {
    Start(Config),
    Stop,
    Restart(Config),
    Shutdown,
}

#[derive(Clone, Default)]
pub struct Status {
    pub running: bool,
    pub loaded: bool,
    pub idle_secs: Option<f64>,
    pub phase: String,
    pub error: Option<String>,
    pub log: Vec<String>,
}

pub struct Supervisor {
    tx: Sender<Cmd>,
    status: Arc<Mutex<Status>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl Supervisor {
    pub fn new() -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<Cmd>();
        let status = Arc::new(Mutex::new(Status {
            phase: "Starting…".to_string(),
            ..Default::default()
        }));
        let worker = std::thread::spawn({
            let status = status.clone();
            move || Worker::new(rx, status).run()
        });
        Self { tx, status, worker: Some(worker) }
    }

    pub fn status(&self) -> Status {
        self.status.lock().map(|s| s.clone()).unwrap_or_default()
    }

    pub fn send(&self, cmd: Cmd) {
        let _ = self.tx.send(cmd);
    }

    pub fn shutdown(&mut self) {
        let _ = self.tx.send(Cmd::Shutdown);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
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
    child: Option<Child>,
    config: Option<Config>,
}

impl Worker {
    fn new(rx: Receiver<Cmd>, status: Arc<Mutex<Status>>) -> Self {
        Self { rx, status, child: None, config: None }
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
        if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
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
        self.stop();
        self.config = Some(config.clone());
        self.mutate(|status| {
            status.error = None;
            status.running = false;
            status.loaded = false;
        });

        if let Err(err) = self.ensure_env(&config) {
            self.set_error(&format!("setup failed: {err:#}"));
            return;
        }

        let python = venv_python();
        let bridge = data_dir().join("bridge.py");
        self.set_phase("Starting bridge…");

        let mut command = Command::new(&python);
        command
            .arg(&bridge)
            .env("COHERE_STT_MODEL", &config.model)
            .env("COHERE_STT_PORT", config.port.to_string())
            .env("COHERE_STT_IDLE_SECS", config.idle_secs.to_string())
            .env("COHERE_STT_TRANSCRIPT_MODE", &config.transcript_mode)
            .env("COHERE_STT_PREWARM", if config.prewarm { "1" } else { "0" })
            .env("COHERE_STT_FORCE_LANGUAGE", &config.force_language)
            .env("COHERE_STT_DB", &config.anarlog_db)
            .env("PYTHONUNBUFFERED", "1")
            .env("HF_HUB_DISABLE_TELEMETRY", "1")
            .env("TOKENIZERS_PARALLELISM", "false")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        match command.spawn() {
            Ok(mut child) => {
                if let Some(stdout) = child.stdout.take() {
                    self.pipe(stdout);
                }
                if let Some(stderr) = child.stderr.take() {
                    self.pipe(stderr);
                }
                self.child = Some(child);
                self.mutate(|status| status.running = true);
            }
            Err(err) => self.set_error(&format!("could not start bridge: {err}")),
        }
    }

    fn pipe<R: std::io::Read + Send + 'static>(&self, source: R) {
        let status = self.status.clone();
        let path = data_dir().join("bridge.log");
        std::thread::spawn(move || {
            let reader = BufReader::new(source);
            for line in reader.lines().map_while(Result::ok) {
                if let Ok(mut file) =
                    std::fs::OpenOptions::new().create(true).append(true).open(&path)
                {
                    let _ = writeln!(file, "{line}");
                }
                if let Ok(mut guard) = status.lock() {
                    guard.log.push(line);
                    if guard.log.len() > 400 {
                        let excess = guard.log.len() - 400;
                        guard.log.drain(0..excess);
                    }
                }
            }
        });
    }

    fn stop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        self.mutate(|status| {
            status.running = false;
            status.loaded = false;
            status.idle_secs = None;
        });
        self.set_phase("Stopped");
    }

    fn set_error(&self, message: &str) {
        self.push_log(format!("ERROR {message}"));
        self.mutate(|status| {
            status.error = Some(message.to_string());
            status.running = false;
            status.phase = "Error".to_string();
        });
    }

    fn poll_health(&mut self) {
        let exited = match self.child.as_mut() {
            Some(child) => matches!(child.try_wait(), Ok(Some(_))),
            None => false,
        };
        if exited {
            self.child = None;
            self.mutate(|status| status.running = false);
            self.set_error("bridge process exited — see log");
            return;
        }
        let Some(config) = self.config.clone() else { return };
        if self.child.is_none() {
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
                    self.mutate(|status| {
                        status.running = true;
                        status.loaded = loaded;
                        status.idle_secs = idle;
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
                // Port not accepting yet; keep the phase but do not fail loudly.
                self.mutate(|status| {
                    if status.running {
                        status.phase = "Starting bridge…".to_string();
                    }
                });
            }
        }
    }

    fn ensure_env(&self, config: &Config) -> anyhow::Result<()> {
        let dir = data_dir();
        std::fs::create_dir_all(&dir)?;
        let bridge = dir.join("bridge.py");
        std::fs::write(&bridge, include_str!("bridge.py"))?;

        let python = venv_python();
        if python.exists() && self.deps_ok(&python) {
            return Ok(());
        }

        self.push_log("setting up Python environment (first run only)".to_string());
        let venv = dir.join("venv");

        if !python.exists() {
            self.set_phase("Creating virtualenv…");
            let uv_ok = Command::new("uv")
                .arg("venv")
                .arg("--python")
                .arg("3.11")
                .arg(&venv)
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if !uv_ok {
                self.push_log("uv unavailable — falling back to python3 -m venv".to_string());
                let status = Command::new("python3")
                    .arg("-m")
                    .arg("venv")
                    .arg(&venv)
                    .status()?;
                anyhow::ensure!(status.success(), "python3 -m venv failed");
            }
        }

        self.set_phase("Installing mlx-audio (a few minutes)…");
        let installed = Command::new("uv")
            .arg("pip")
            .arg("install")
            .arg("--python")
            .arg(&python)
            .args(DEPS)
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
            || Command::new(venv.join("bin/pip"))
                .arg("install")
                .args(DEPS)
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
        anyhow::ensure!(installed, "dependency install failed");

        // Warm the checkpoint so the first transcription is not a surprise.
        self.set_phase("Downloading model…");
        self.push_log(format!("pre-downloading {}", config.model));
        let _ = Command::new(&python)
            .arg("-c")
            .arg(format!(
                "from huggingface_hub import snapshot_download; snapshot_download({:?})",
                config.model
            ))
            .status();

        anyhow::ensure!(self.deps_ok(&python), "python environment incomplete");
        Ok(())
    }

    fn deps_ok(&self, python: &Path) -> bool {
        Command::new(python)
            .arg("-c")
            .arg("import mlx_audio, fastapi, uvicorn, multipart")
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }
}

pub fn venv_python() -> PathBuf {
    data_dir().join("venv/bin/python")
}

pub fn log_path() -> PathBuf {
    data_dir().join("bridge.log")
}

pub fn ensure_bridge_script() -> anyhow::Result<PathBuf> {
    let dir = data_dir();
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("bridge.py");
    std::fs::write(&path, include_str!("bridge.py"))?;
    Ok(path)
}
