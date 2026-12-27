use crate::config::{data_dir, Config, ModelEntry};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const DEPS: &[&str] = &[
    "fastapi",
    "uvicorn[standard]",
    "python-multipart",
    "numpy",
    "miniaudio",
];
/// MLX ships Linux wheels for CUDA and CPU; macOS wheels are Metal-only.
/// Windows has no MLX, so the engine runs CTranslate2 models through
/// faster-whisper there.
fn platform_deps() -> Vec<String> {
    #[cfg(target_os = "linux")]
    {
        if let Some(extra) = std::env::var("STT_BRIDGE_MLX")
            .ok()
            .filter(|value| !value.trim().is_empty())
        {
            return vec![extra];
        }
        if let Some(extra) = cuda_extra() {
            return vec![extra.to_string()];
        }
        vec!["mlx[cpu]".to_string()]
    }
    #[cfg(target_os = "macos")]
    {
        vec!["mlx-audio".to_string()]
    }
    #[cfg(target_os = "windows")]
    {
        vec!["faster-whisper".to_string()]
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        Vec::new()
    }
}

/// Driver and compute capability from `nvidia-smi`, e.g. "550.107.02, 8.6".
#[cfg(target_os = "linux")]
fn cuda_extra() -> Option<&'static str> {
    let probe = |query: &str| {
        Command::new("nvidia-smi")
            .args(["--query-gpu", query, "--format=csv,noheader"])
            .output()
            .ok()
            .filter(|out| out.status.success())
            .and_then(|out| {
                String::from_utf8_lossy(&out.stdout)
                    .lines()
                    .next()
                    .map(str::to_string)
            })
    };
    // compute_cap is missing on drivers that predate the field.
    probe("driver_version,compute_cap")
        .or_else(|| probe("driver_version"))
        .and_then(|line| choose_mlx_extra(&line))
}

/// MLX needs driver 550.54.14 and SM 7.5 for CUDA 12, driver 580 for CUDA 13.
#[cfg(any(target_os = "linux", test))]
fn choose_mlx_extra(line: &str) -> Option<&'static str> {
    let mut fields = line.split(',').map(str::trim);
    let mut driver = fields.next()?.split('.');
    let major: u32 = driver.next()?.parse().ok()?;
    let minor: u32 = driver.next().and_then(|m| m.parse().ok()).unwrap_or(0);
    if let Some(sm) = fields.next().and_then(|sm| sm.parse::<f32>().ok()) {
        if sm < 7.5 {
            return None;
        }
    }
    if major >= 580 {
        return Some("mlx[cuda13]");
    }
    if major > 550 || (major == 550 && minor >= 54) {
        return Some("mlx[cuda12]");
    }
    None
}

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
    child: Option<Child>,
    native: Option<crate::tinyasr::server::RunningServer>,
    config: Option<Config>,
    abort: Arc<AtomicBool>,
}

impl Worker {
    fn new(rx: Receiver<Cmd>, status: Arc<Mutex<Status>>, abort: Arc<AtomicBool>) -> Self {
        Self {
            rx,
            status,
            child: None,
            native: None,
            config: None,
            abort,
        }
    }

    /// Spawns a long-running setup command and keeps the worker responsive:
    /// Stop/Shutdown and `abort` both kill it instead of blocking the UI.
    fn run_setup(&mut self, command: &mut Command) -> anyhow::Result<()> {
        let mut child = command.spawn()?;
        loop {
            if self.abort.load(Ordering::Relaxed) {
                let _ = child.kill();
                let _ = child.wait();
                anyhow::bail!("cancelled");
            }
            match self.rx.try_recv() {
                Ok(Cmd::Shutdown) | Ok(Cmd::Stop) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    self.abort.store(true, Ordering::Relaxed);
                    anyhow::bail!("cancelled");
                }
                Ok(_) | Err(std::sync::mpsc::TryRecvError::Empty) => {}
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    anyhow::bail!("cancelled");
                }
            }
            match child.try_wait()? {
                Some(status) => {
                    anyhow::ensure!(status.success(), "command failed: {status}");
                    return Ok(());
                }
                None => std::thread::sleep(Duration::from_millis(150)),
            }
        }
    }

    /// Uses uv to obtain CPython 3.11, then lets CPython create the venv.
    /// `uv venv` writes a Windows trampoline that can fail to follow uv's
    /// managed-Python junction and then cannot launch at all.
    fn uv_python(&mut self, uv: &Path) -> anyhow::Result<Option<PathBuf>> {
        if let Some(path) = query_uv_python(uv) {
            return Ok(Some(path));
        }
        let mut install = Command::new(uv);
        install.args(["python", "install", "3.11"]);
        self.run_setup(&mut install)?;
        Ok(query_uv_python(uv))
    }

    fn create_venv(&mut self, uv: Option<&Path>, venv: &Path) -> anyhow::Result<()> {
        let mut uv_error = None;
        if let Some(uv) = uv {
            match self.uv_python(uv) {
                Ok(Some(base)) => {
                    let mut command = Command::new(&base);
                    command.args(["-m", "venv", "--clear"]).arg(venv);
                    match self.run_setup(&mut command) {
                        Ok(()) => return Ok(()),
                        Err(err) if self.abort.load(Ordering::Relaxed) => return Err(err),
                        Err(err) => uv_error = Some(err),
                    }
                }
                Ok(None) => uv_error = Some(anyhow::anyhow!("could not find Python 3.11 with uv")),
                Err(err) if self.abort.load(Ordering::Relaxed) => return Err(err),
                Err(err) => uv_error = Some(err),
            }
        }
        let Some((python_exe, prefix)) = find_python() else {
            return match uv_error {
                Some(err) => Err(err),
                None => Err(anyhow::anyhow!(
                    "uv or python3 is required to set up the local engine environment"
                )),
            };
        };
        self.push_log(format!(
            "creating virtualenv with {} -m venv",
            python_exe.display()
        ));
        let mut command = Command::new(&python_exe);
        command
            .args(&prefix)
            .args(["-m", "venv", "--clear"])
            .arg(venv);
        self.run_setup(&mut command)?;
        Ok(())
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

        if let Some(entry) = crate::tinyasr::entry(&config.model) {
            self.start_tinyasr(config, entry);
            return;
        }

        if let Err(err) = self.ensure_env(&config.clone()) {
            self.set_error(&format!("setup failed: {err:#}"));
            return;
        }
        let python = venv_python();
        let bridge = data_dir().join("bridge.py");
        self.set_phase("Starting bridge…");

        let mut command = Command::new(&python);
        command
            .arg(&bridge)
            .env("STT_BRIDGE_MODEL", &config.model)
            .env("STT_BRIDGE_PORT", config.port.to_string())
            .env("STT_BRIDGE_IDLE_SECS", config.idle_secs.to_string())
            .env("STT_BRIDGE_TRANSCRIPT_MODE", &config.transcript_mode)
            .env("STT_BRIDGE_LANGUAGE", &config.language)
            .env("STT_BRIDGE_API_DEEPGRAM", flag(config.api.deepgram))
            .env("STT_BRIDGE_API_OPENAI", flag(config.api.openai))
            .env("STT_BRIDGE_WARM_MODE", &config.warm.mode)
            .env("STT_BRIDGE_WARM_TARGET", &config.warm.target)
            .env("STT_BRIDGE_WARM_QUERY", &config.warm.query)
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

    fn start_tinyasr(&mut self, config: Config, entry: ModelEntry) {
        if let Err(err) = self.prepare_tinyasr(&entry) {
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
        self.set_phase("Starting bridge…");
        match crate::tinyasr::server::RunningServer::start(config.clone(), entry) {
            Ok(server) => {
                self.push_log(format!(
                    "started native TinyASR engine for {}",
                    config.model
                ));
                self.native = Some(server);
                self.mutate(|status| status.running = true);
            }
            Err(err) => self.set_error(&format!("could not start bridge: {err:#}")),
        }
    }

    fn prepare_tinyasr(&mut self, entry: &ModelEntry) -> anyhow::Result<()> {
        if crate::tinyasr::is_cached(entry) {
            return Ok(());
        }
        self.set_phase("Downloading model…");
        self.push_log(format!("pre-downloading {}", entry.id));
        let status = self.status.clone();
        let result = crate::tinyasr::download(entry, |downloaded, total, file| {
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

    fn pipe<R: std::io::Read + Send + 'static>(&self, source: R) {
        let status = self.status.clone();
        let path = data_dir().join("bridge.log");
        std::thread::spawn(move || {
            let reader = BufReader::new(source);
            for line in reader.lines().map_while(Result::ok) {
                if let Ok(mut file) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&path)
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
        if let Some(mut server) = self.native.take() {
            server.stop();
        }
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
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
        let Some(config) = self.config.clone() else {
            return;
        };
        if self.child.is_none() && self.native.is_none() {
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
                        status.phase = "Starting bridge…".to_string();
                    }
                });
            }
        }
    }

    fn ensure_env(&mut self, config: &Config) -> anyhow::Result<()> {
        let dir = data_dir();
        std::fs::create_dir_all(&dir)?;
        let bridge = dir.join("bridge.py");
        std::fs::write(&bridge, include_str!("bridge.py"))?;
        record_model(&dir, &config.model);

        let python = venv_python();
        let venv = dir.join("venv");
        let deps = platform_deps();
        let marker = dir.join("mlx-backend");
        let recorded = std::fs::read_to_string(&marker).unwrap_or_default();
        let backend_changed = recorded.trim() != deps.join(" ");

        if venv.exists() && !python_works(&python) {
            self.push_log("replacing an unusable Python environment".to_string());
            std::fs::remove_dir_all(&venv)?;
        }

        if python.exists() && self.deps_ok(&python) && !backend_changed {
            if let Err(err) = self.prepare_model(&python, &dir, &config.model) {
                if self.abort.load(Ordering::Relaxed) || err.to_string().contains("cancelled") {
                    anyhow::bail!("cancelled");
                }
                self.push_log(format!(
                    "model pre-download failed (continues on first use): {err}"
                ));
            }
            return Ok(());
        }

        #[cfg(target_os = "linux")]
        if python.exists() && backend_changed {
            self.push_log(format!("python backend changed to {}", deps.join(" ")));
            if let Some(uv) = find_uv() {
                let _ = self.run_setup(
                    Command::new(uv)
                        .args(["pip", "uninstall", "--python"])
                        .arg(&python)
                        .args(["mlx-cpu", "mlx-cuda-12", "mlx-cuda-13"]),
                );
            }
        }

        self.push_log("setting up Python environment (first run only)".to_string());

        if !python.exists() {
            self.set_phase("Creating virtualenv…");
            self.create_venv(find_uv().as_deref(), &venv)?;
        }

        self.set_phase("Installing the Python engine (a few minutes)…");
        if !deps.is_empty() {
            self.push_log(format!("python backend: {}", deps.join(" ")));
        }
        let uv_install = match find_uv() {
            Some(uv) => self.run_setup(
                Command::new(uv)
                    .args(["pip", "install", "--python"])
                    .arg(&python)
                    .args(DEPS)
                    .args(&deps),
            ),
            None => anyhow::Result::Err(anyhow::anyhow!("uv not found")),
        };
        if uv_install.is_err() {
            if self.abort.load(Ordering::Relaxed) {
                anyhow::bail!("cancelled");
            }
            self.run_setup(
                Command::new(&python)
                    .args(["-m", "pip", "install"])
                    .args(DEPS)
                    .args(&deps),
            )?;
        }
        std::fs::write(&marker, deps.join(" ")).ok();

        if let Err(err) = self.prepare_model(&python, &dir, &config.model) {
            if self.abort.load(Ordering::Relaxed) || err.to_string().contains("cancelled") {
                anyhow::bail!("cancelled");
            }
            self.push_log(format!(
                "model pre-download failed (continues on first use): {err}"
            ));
        }

        anyhow::ensure!(self.deps_ok(&python), "python environment incomplete");
        Ok(())
    }

    /// Downloads the selected model ahead of time when it is not already in the
    /// local cache, keeping `status.download` updated for progress bars.
    fn prepare_model(&mut self, python: &Path, dir: &Path, model: &str) -> anyhow::Result<()> {
        let ready = dir.join("models-ready.txt");
        if list_contains(&ready, model) {
            return Ok(());
        }
        if !model.contains('/') || model.starts_with('.') || Path::new(model).is_absolute() {
            return Ok(());
        }
        self.set_phase("Downloading model…");
        self.push_log(format!("pre-downloading {model}"));
        let script = downloader_script()?;
        let progress = dir.join("download-progress.json");
        let result = self.run_download(python, &script, model, &progress);
        self.mutate(|status| status.download = None);
        let _ = std::fs::remove_file(&progress);
        let _ = std::fs::remove_file(dir.join("download-progress.tmp"));
        result?;
        append_line(&ready, model);
        Ok(())
    }

    fn run_download(
        &mut self,
        python: &Path,
        script: &Path,
        model: &str,
        progress_path: &Path,
    ) -> anyhow::Result<()> {
        let _ = std::fs::remove_file(progress_path);
        let mut child = Command::new(python)
            .arg(script)
            .arg(model)
            .arg(progress_path)
            .spawn()?;
        loop {
            if self.abort.load(Ordering::Relaxed) {
                let _ = child.kill();
                let _ = child.wait();
                anyhow::bail!("cancelled");
            }
            match self.rx.try_recv() {
                Ok(Cmd::Shutdown) | Ok(Cmd::Stop) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    self.abort.store(true, Ordering::Relaxed);
                    anyhow::bail!("cancelled");
                }
                Ok(_) | Err(std::sync::mpsc::TryRecvError::Empty) => {}
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    anyhow::bail!("cancelled");
                }
            }
            if let Ok(text) = std::fs::read_to_string(progress_path) {
                if let Ok(download) = serde_json::from_str::<DownloadProgress>(&text) {
                    self.mutate(|status| status.download = Some(download));
                }
            }
            match child.try_wait()? {
                Some(status) => {
                    anyhow::ensure!(status.success(), "download command failed: {status}");
                    return Ok(());
                }
                None => std::thread::sleep(Duration::from_millis(150)),
            }
        }
    }

    fn deps_ok(&self, python: &Path) -> bool {
        let check = if cfg!(target_os = "windows") {
            "import faster_whisper, fastapi, uvicorn, multipart, numpy, miniaudio"
        } else {
            "import mlx_audio, fastapi, uvicorn, multipart, numpy, miniaudio"
        };
        Command::new(python)
            .arg("-c")
            .arg(check)
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }
}

/// A program shipped next to the app: `uv.exe` in the Windows zip, `uv` in
/// the Linux tarball and AppImage.
fn bundled_program(name: &str) -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    let file = if cfg!(target_os = "windows") {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    for folder in [
        dir.to_path_buf(),
        dir.join("tools"),
        dir.join("bin"),
        dir.join("usr/bin"),
    ] {
        let candidate = folder.join(&file);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn runs(program: &Path, prefix: &[&str]) -> bool {
    Command::new(program)
        .args(prefix)
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

/// Whether a virtualenv interpreter actually starts.
fn python_works(python: &Path) -> bool {
    Command::new(python)
        .args(["-c", "import sys"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

/// Asks uv for a CPython 3.11 path, preferring the junction-resolved path.
fn query_uv_python(uv: &Path) -> Option<PathBuf> {
    for resolve in [true, false] {
        let mut command = Command::new(uv);
        command.args(["python", "find"]);
        if resolve {
            command.arg("--resolve-links");
        }
        command.arg("3.11");
        command.stdin(Stdio::null()).stderr(Stdio::null());
        let Ok(output) = command.output() else {
            continue;
        };
        if !output.status.success() {
            continue;
        }
        let text = String::from_utf8_lossy(&output.stdout);
        if let Some(line) = text.lines().rev().find(|line| !line.trim().is_empty()) {
            let path = PathBuf::from(line.trim());
            if path.is_file() {
                return Some(path);
            }
        }
    }
    None
}

/// uv from the bundle, PATH, or the places its installers use.
fn find_uv() -> Option<PathBuf> {
    if let Some(path) = bundled_program("uv") {
        return Some(path);
    }
    if runs(Path::new("uv"), &[]) {
        return Some(PathBuf::from("uv"));
    }
    let mut candidates: Vec<PathBuf> = vec![
        PathBuf::from("/opt/homebrew/bin/uv"),
        PathBuf::from("/usr/local/bin/uv"),
    ];
    if let Ok(home) = std::env::var("HOME") {
        candidates.push(PathBuf::from(&home).join(".local/bin/uv"));
        candidates.push(PathBuf::from(&home).join(".cargo/bin/uv"));
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        candidates.push(PathBuf::from(&profile).join(".local/bin/uv.exe"));
        candidates.push(PathBuf::from(&profile).join(".cargo/bin/uv.exe"));
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        candidates.push(PathBuf::from(local).join("Programs/uv/uv.exe"));
    }
    candidates.into_iter().find(|path| path.is_file())
}

/// A Python 3 launcher and the arguments it needs before `-m`. Windows often
/// has `py` or `python` rather than `python3`.
fn find_python() -> Option<(PathBuf, Vec<&'static str>)> {
    let candidates: &[(&str, &[&str])] = if cfg!(target_os = "windows") {
        &[("python3", &[]), ("python", &[]), ("py", &["-3"])]
    } else {
        &[("python3", &[]), ("python", &[])]
    };
    for (name, prefix) in candidates {
        if runs(Path::new(name), prefix) {
            return Some((PathBuf::from(name), prefix.to_vec()));
        }
    }
    for extra in [
        "/usr/bin/python3",
        "/opt/homebrew/bin/python3",
        "/usr/local/bin/python3",
    ] {
        if Path::new(extra).is_file() {
            return Some((PathBuf::from(extra), Vec::new()));
        }
    }
    None
}

/// Remember which checkpoints this app downloaded, so uninstall can offer to
/// delete them without touching models other tools put in the same cache.
fn record_model(dir: &Path, model: &str) {
    if !model.contains('/') || model.starts_with('.') || Path::new(model).is_absolute() {
        return;
    }
    append_line(&dir.join("models-used.txt"), model);
}

fn list_contains(path: &Path, value: &str) -> bool {
    std::fs::read_to_string(path)
        .map(|text| text.lines().any(|line| line == value))
        .unwrap_or(false)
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

fn flag(enabled: bool) -> &'static str {
    if enabled {
        "1"
    } else {
        "0"
    }
}

pub fn venv_python() -> PathBuf {
    if cfg!(target_os = "windows") {
        data_dir().join("venv/Scripts/python.exe")
    } else {
        data_dir().join("venv/bin/python")
    }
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

/// Writes the embedded model downloader and returns its path.
pub fn downloader_script() -> anyhow::Result<PathBuf> {
    let dir = data_dir();
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("download.py");
    std::fs::write(&path, include_str!("download.py"))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::{choose_mlx_extra, python_works};
    use std::path::Path;

    #[test]
    fn picks_the_cuda_backend_the_driver_supports() {
        assert_eq!(choose_mlx_extra("550.107.02, 8.6"), Some("mlx[cuda12]"));
        assert_eq!(choose_mlx_extra("580.65.06, 9.0"), Some("mlx[cuda13]"));
        assert_eq!(choose_mlx_extra("550.54.14, 7.5"), Some("mlx[cuda12]"));
    }

    #[test]
    fn refuses_drivers_and_gpus_below_the_floor() {
        assert_eq!(choose_mlx_extra("550.40.07, 8.0"), None);
        assert_eq!(choose_mlx_extra("470.82.01, 8.0"), None);
        assert_eq!(choose_mlx_extra("550.107.02, 7.0"), None);
        assert_eq!(choose_mlx_extra("nonsense"), None);
    }

    #[test]
    fn accepts_a_driver_line_without_a_compute_capability() {
        assert_eq!(choose_mlx_extra("555.42.02"), Some("mlx[cuda12]"));
    }

    #[test]
    fn a_missing_interpreter_is_not_usable() {
        assert!(!python_works(Path::new("/no/such/python")));
    }
}
