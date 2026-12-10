use crate::config::{data_dir, normalize_model, registry, Config, ModelEntry};
use crate::supervisor::{self, Cmd, Status, Supervisor};
use eframe::egui;
use std::sync::mpsc::{Receiver, Sender};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
pub enum Action {
    Open,
    Restart,
    CopyEndpoint,
    Uninstall,
    Quit,
}

pub struct App {
    config: Config,
    draft: Config,
    dirty: bool,
    sup: Supervisor,
    status: Status,
    tray: Option<crate::tray::Tray>,
    actions: Receiver<Action>,
    copied_until: Option<Instant>,
    show_logs: bool,
    quit: bool,
    snapshot: Option<std::path::PathBuf>,
    snapshot_frames: u32,
    snapshot_taken: bool,
    snapshot_image: std::sync::Arc<std::sync::Mutex<Option<egui::ColorImage>>>,
    start_hidden: bool,
    form_error: Option<String>,
    models: Vec<ModelEntry>,
    uninstall: Option<Uninstall>,
    update: UpdateState,
    update_tx: Sender<UpdateMsg>,
    update_rx: Receiver<UpdateMsg>,
}

#[derive(Default)]
enum UpdateState {
    #[default]
    Idle,
    Checking,
    Latest,
    Available(crate::updates::Release),
    Downloading(crate::updates::Release),
    Ready(std::path::PathBuf, String),
    Failed,
}

enum UpdateMsg {
    Checked(Result<Option<crate::updates::Release>, String>),
    Downloaded(Result<std::path::PathBuf, String>, String),
}

/// What the uninstall dialog is offering to delete, measured when it opens.
struct Uninstall {
    bundle: Option<std::path::PathBuf>,
    bundle_size: u64,
    support_size: u64,
    models: Vec<crate::uninstall::CachedModel>,
    delete_models: bool,
    brew: bool,
}

impl App {
    pub fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        let config = Config::load();
        if !Config::config_path().exists() {
            let _ = config.save();
        }
        let sup = Supervisor::new();
        if config.start_on_launch {
            sup.send(Cmd::Start(config.clone()));
        }
        if let Err(err) = supervisor::ensure_bridge_script() {
            eprintln!("could not write bridge.py: {err:#}");
        }

        let (update_tx, update_rx) = std::sync::mpsc::channel();
        let (tx, actions) = std::sync::mpsc::channel();
        let tray = match crate::tray::Tray::new(tx) {
            Ok(tray) => Some(tray),
            Err(err) => {
                eprintln!("tray unavailable: {err:#}");
                None
            }
        };

        let mut app = Self {
            draft: config.clone(),
            config,
            dirty: false,
            sup,
            status: Status::default(),
            tray,
            actions,
            copied_until: None,
            show_logs: false,
            quit: false,
            snapshot: std::env::var_os("STT_BRIDGE_TRAY_SNAPSHOT").map(std::path::PathBuf::from),
            snapshot_frames: 0,
            snapshot_taken: false,
            snapshot_image: Default::default(),
            start_hidden: std::env::var("STT_BRIDGE_TRAY_VISIBLE").is_err(),
            form_error: None,
            models: registry(),
            uninstall: None,
            update: UpdateState::Idle,
            update_tx,
            update_rx,
        };
        if app.config.check_updates && update_check_due() {
            app.start_check();
        }
        app
    }

    fn apply(&mut self) {
        self.draft.model = normalize_model(&self.draft.model);
        if let Err(error) = self.draft.validate() {
            self.form_error = Some(error);
            return;
        }
        self.form_error = None;
        self.config = self.draft.clone();
        if let Err(err) = self.config.save() {
            eprintln!("could not save config: {err:#}");
        }
        self.sup.send(Cmd::Restart(self.config.clone()));
        self.dirty = false;
    }

    fn mark_dirty(&mut self) {
        self.dirty = self.draft.model != self.config.model
            || self.draft.port != self.config.port
            || self.draft.idle_secs != self.config.idle_secs
            || self.draft.transcript_mode != self.config.transcript_mode
            || self.draft.language != self.config.language
            || self.draft.api.deepgram != self.config.api.deepgram
            || self.draft.api.openai != self.config.api.openai
            || self.draft.warm.mode != self.config.warm.mode
            || self.draft.warm.target != self.config.warm.target
            || self.draft.warm.query != self.config.warm.query
            || self.draft.start_on_launch != self.config.start_on_launch
            || self.draft.check_updates != self.config.check_updates;
    }

    fn handle_actions(&mut self, ctx: &egui::Context) {
        while let Ok(action) = self.actions.try_recv() {
            match action {
                Action::Open => {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
                    ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
                }
                Action::Restart => self.sup.send(Cmd::Restart(self.config.clone())),
                Action::CopyEndpoint => {
                    copy_to_clipboard(&self.config.endpoint());
                    self.copied_until = Some(Instant::now() + Duration::from_secs(2));
                }
                Action::Uninstall => {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
                    ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
                    self.open_uninstall();
                }
                Action::Quit => self.quit = true,
            }
        }
    }

    fn snapshot_tick(&mut self, ctx: &egui::Context) {
        let Some(path) = self.snapshot.clone() else {
            return;
        };
        self.snapshot_frames += 1;
        if !self.snapshot_taken {
            if self.snapshot_frames > 45 {
                let slot = self.snapshot_image.clone();
                let callback = egui::ScreenshotCallback::new(
                    move |image: std::sync::Arc<egui::ColorImage>| {
                        if let Ok(mut guard) = slot.lock() {
                            *guard = Some((*image).clone());
                        }
                    },
                );
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(callback));
                self.snapshot_taken = true;
            } else {
                ctx.request_repaint();
            }
            return;
        }
        let image = self
            .snapshot_image
            .lock()
            .ok()
            .and_then(|guard| guard.clone());
        if let Some(image) = image {
            if let Err(err) = write_png(&path, &image) {
                eprintln!("snapshot failed: {err:#}");
            }
            self.quit = true;
        } else {
            ctx.request_repaint();
        }
    }

    fn status(&self) -> (String, egui::Color32) {
        if let Some(err) = &self.status.error {
            return (
                format!("Error — {err}"),
                egui::Color32::from_rgb(220, 90, 80),
            );
        }
        if !self.status.running {
            return (
                self.status.phase.clone(),
                egui::Color32::from_rgb(150, 150, 150),
            );
        }
        let memory = if self.status.loaded {
            "model in memory"
        } else {
            "weights released"
        };
        (
            format!("Running — {memory}"),
            egui::Color32::from_rgb(120, 190, 120),
        )
    }

    fn copied_label(&self) -> &'static str {
        if self
            .copied_until
            .map(|t| t > Instant::now())
            .unwrap_or(false)
        {
            "Copied"
        } else {
            "Copy"
        }
    }

    // ---- blocks ---------------------------------------------------------

    fn header(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.heading("STT Bridge");
            ui.add_space(8.0);
            let (text, color) = self.status();
            egui::Frame::new()
                .fill(color.gamma_multiply(0.18))
                .corner_radius(10.0)
                .inner_margin(egui::Margin::symmetric(8, 3))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let (rect, _) =
                            ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
                        ui.painter().circle_filled(rect.center(), 3.5, color);
                        ui.label(egui::RichText::new(text).color(color).small());
                    });
                });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .small_button("Folder")
                    .on_hover_text("Open the support folder")
                    .clicked()
                {
                    open_path(&data_dir());
                }
                if ui
                    .selectable_label(self.show_logs, "Logs")
                    .on_hover_text("Show the bridge log")
                    .clicked()
                {
                    self.show_logs = !self.show_logs;
                }
                self.update_button(ui);
            });
        });
        if let Some(capabilities) = &self.status.capabilities {
            ui.label(
                egui::RichText::new(format!("detected: {capabilities}"))
                    .small()
                    .weak(),
            );
        }
    }

    fn server_block(&mut self, ui: &mut egui::Ui) {
        section_label(ui, "Server");
        ui.horizontal(|ui| {
            let mut url = self.config.endpoint();
            ui.add(
                egui::TextEdit::singleline(&mut url)
                    .font(egui::TextStyle::Monospace)
                    .desired_width(ui.available_width() - 72.0),
            );
            if ui.button(self.copied_label()).clicked() {
                copy_to_clipboard(&self.config.endpoint());
                self.copied_until = Some(Instant::now() + Duration::from_secs(2));
            }
        });
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.draft.api.deepgram, "Deepgram");
            ui.checkbox(&mut self.draft.api.openai, "OpenAI");
            ui.label(egui::RichText::new("POST /v1/listen").small().color(
                if self.draft.api.deepgram {
                    ui.visuals().weak_text_color()
                } else {
                    ui.visuals().weak_text_color().gamma_multiply(0.45)
                },
            ));
            ui.label(
                egui::RichText::new("POST /v1/audio/transcriptions")
                    .small()
                    .color(if self.draft.api.openai {
                        ui.visuals().weak_text_color()
                    } else {
                        ui.visuals().weak_text_color().gamma_multiply(0.45)
                    }),
            );
        });
    }

    fn model_block(&mut self, ui: &mut egui::Ui) {
        section_label(ui, "Model");
        let selected = self
            .models
            .iter()
            .find(|entry| entry.id == self.draft.model)
            .map(|entry| format!("{} — {}", entry.label, entry.size))
            .unwrap_or_else(|| "Custom".to_string());
        egui::ComboBox::from_id_salt("registry")
            .width(ui.available_width())
            .selected_text(selected)
            .show_ui(ui, |ui| {
                let mut family = String::new();
                for entry in &self.models {
                    if entry.family != family {
                        family = entry.family.clone();
                        ui.add_space(4.0);
                        ui.label(egui::RichText::new(&family).small().weak());
                    }
                    let label = if entry.size.is_empty() {
                        entry.label.clone()
                    } else {
                        format!("{} — {}", entry.label, entry.size)
                    };
                    ui.selectable_value(&mut self.draft.model, entry.id.clone(), label);
                }
            });
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("id").small().weak());
            ui.add(
                egui::TextEdit::singleline(&mut self.draft.model)
                    .font(egui::TextStyle::Monospace)
                    .hint_text("repo id, huggingface.co link, or local path")
                    .desired_width(f32::INFINITY),
            );
        });
        match self
            .models
            .iter()
            .find(|entry| entry.id == self.draft.model)
        {
            Some(entry) => {
                if !entry.tags.is_empty() {
                    ui.label(egui::RichText::new(entry.tags.join(" · ")).small().weak());
                }
                if !entry.note.is_empty() {
                    ui.label(egui::RichText::new(&entry.note).small().weak());
                }
            }
            None => {
                ui.label(
                    egui::RichText::new("Unlisted checkpoint — capabilities are probed on load.")
                        .small()
                        .weak(),
                );
            }
        }
    }

    fn behaviour_block(&mut self, ui: &mut egui::Ui) {
        section_label(ui, "Behaviour");
        self.behaviour_fields(ui);
    }

    fn behaviour_fields(&mut self, ui: &mut egui::Ui) {
        egui::Grid::new("behaviour")
            .num_columns(2)
            .spacing([12.0, 8.0])
            .show(ui, |ui| {
                ui.label("Port");
                ui.add(egui::DragValue::new(&mut self.draft.port).range(1024..=65535));
                ui.end_row();

                ui.label("Release weights");
                ui.horizontal(|ui| {
                    ui.add(
                        egui::DragValue::new(&mut self.draft.idle_secs)
                            .range(30..=7200)
                            .suffix(" s"),
                    );
                    ui.label(egui::RichText::new("after the last request").small().weak());
                });
                ui.end_row();

                ui.label("Warm the model");
                egui::ComboBox::from_id_salt("warm-mode")
                    .selected_text(warm_label(&self.draft.warm.mode))
                    .show_ui(ui, |ui| {
                        for (value, label) in [
                            ("none", "never"),
                            ("process", "while an app runs"),
                            ("sqlite", "while a database changes"),
                        ] {
                            ui.selectable_value(
                                &mut self.draft.warm.mode,
                                value.to_string(),
                                label,
                            );
                        }
                    });
                ui.end_row();

                if self.draft.warm.mode != "none" {
                    ui.label(match self.draft.warm.mode.as_str() {
                        "process" => "App names",
                        _ => "Database",
                    });
                    if self.draft.warm.mode == "sqlite" && self.draft.warm.target.is_empty() {
                        self.draft.warm.target = crate::config::default_anarlog_db();
                        self.draft.warm.query = crate::config::WARM_QUERY_ANARLOG.to_string();
                    }
                    ui.add(
                        egui::TextEdit::singleline(&mut self.draft.warm.target)
                            .hint_text(match self.draft.warm.mode.as_str() {
                                "process" => "Anarlog, hyprnote",
                                _ => "/path/to/app.db",
                            })
                            .desired_width(280.0),
                    );
                    ui.end_row();
                }

                if self.draft.warm.mode == "sqlite" {
                    ui.label("Active query");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.draft.warm.query)
                            .hint_text("empty = database written to recently")
                            .desired_width(280.0),
                    );
                    ui.end_row();
                }

                ui.label("Transcript");
                ui.horizontal(|ui| {
                    ui.selectable_value(
                        &mut self.draft.transcript_mode,
                        "clean".to_string(),
                        "clean",
                    );
                    ui.selectable_value(
                        &mut self.draft.transcript_mode,
                        "verbatim".to_string(),
                        "verbatim",
                    );
                });
                ui.end_row();

                ui.label("Language");
                ui.add(
                    egui::TextEdit::singleline(&mut self.draft.language)
                        .hint_text("auto")
                        .desired_width(80.0),
                );
                ui.end_row();

                ui.label("On launch");
                ui.checkbox(&mut self.draft.start_on_launch, "start the bridge");
                ui.end_row();

                ui.label("Updates");
                ui.checkbox(&mut self.draft.check_updates, "check once a day");
                ui.end_row();
            });

        if self.draft.warm.mode == "none" && crate::config::anarlog_installed() {
            ui.label(
                egui::RichText::new(
                    "Anarlog found. Pick \"while a database changes\" to pre-load only while a meeting records.",
                )
                .small()
                .weak(),
            );
        }
        if self.draft.warm.mode == "sqlite" {
            ui.label(
                egui::RichText::new(
                    "macOS asks once for access to that database. Denying it leaves the bridge working.",
                )
                .small()
                .weak(),
            );
        }
    }

    fn logs_block(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .show(ui, |ui| {
                for line in &self.status.log {
                    ui.monospace(egui::RichText::new(line).small());
                }
            });
    }

    fn uninstall_block(&mut self, ui: &mut egui::Ui) {
        section_label(ui, "Remove");
        ui.horizontal(|ui| {
            if ui.button("Uninstall STT Bridge…").clicked() {
                self.open_uninstall();
            }
            ui.label(
                egui::RichText::new("Removes the app, its settings and the venv.")
                    .small()
                    .weak(),
            );
        });
    }

    fn open_uninstall(&mut self) {
        let support = data_dir();
        let bundle = crate::uninstall::bundle_path();
        let models = crate::uninstall::cached_models(&crate::uninstall::recorded_models(&support));
        self.uninstall = Some(Uninstall {
            bundle_size: bundle
                .as_deref()
                .map(crate::uninstall::dir_size)
                .unwrap_or(0),
            support_size: crate::uninstall::dir_size(&support),
            bundle,
            models,
            delete_models: true,
            brew: crate::uninstall::installed_by_brew(),
        });
    }

    fn uninstall_dialog(&mut self, ctx: &egui::Context) {
        let Some(state) = self.uninstall.as_mut() else {
            return;
        };
        let mut close = false;
        let mut delete = false;
        let models_size: u64 = state.models.iter().map(|model| model.size).sum();

        egui::Window::new("Uninstall STT Bridge")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.set_width(430.0);
                ui.label("Deleted when you confirm:");
                ui.add_space(6.0);
                if let Some(bundle) = &state.bundle {
                    ui.label(format!(
                        "· {} — {}",
                        bundle.display(),
                        crate::uninstall::human_size(state.bundle_size)
                    ));
                }
                ui.label(format!(
                    "· settings, venv and logs — {}",
                    crate::uninstall::human_size(state.support_size)
                ));

                if state.models.is_empty() {
                    ui.checkbox(
                        &mut state.delete_models,
                        "Downloaded models — none recorded",
                    )
                    .on_disabled_hover_text("The app records each model it downloads.");
                    state.delete_models = false;
                } else {
                    ui.checkbox(
                        &mut state.delete_models,
                        format!(
                            "Downloaded models — {} ({} file{})",
                            crate::uninstall::human_size(models_size),
                            state.models.len(),
                            if state.models.len() == 1 { "" } else { "s" }
                        ),
                    );
                    ui.indent("models", |ui| {
                        for model in &state.models {
                            ui.label(
                                egui::RichText::new(format!(
                                    "{} · {}",
                                    model.id,
                                    crate::uninstall::human_size(model.size)
                                ))
                                .small()
                                .weak(),
                            );
                        }
                    });
                }

                ui.add_space(8.0);
                if state.brew {
                    ui.label(
                        egui::RichText::new(
                            "Installed with Homebrew: run \"brew uninstall --cask stt-bridge\" \
                             afterwards, or Homebrew keeps a stale receipt.",
                        )
                        .small()
                        .weak(),
                    );
                }
                ui.label(
                    egui::RichText::new(
                        "Anarlog keeps its own settings: remove the custom provider there.",
                    )
                    .small()
                    .weak(),
                );
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if ui.button("Cancel").clicked() {
                        close = true;
                    }
                    let danger = egui::Button::new("Delete and quit")
                        .fill(egui::Color32::from_rgb(180, 60, 55));
                    if ui.add(danger).clicked() {
                        delete = true;
                    }
                });
            });

        if close {
            self.uninstall = None;
            return;
        }
        if delete {
            let mut paths = vec![data_dir()];
            if let Some(bundle) = state.bundle.clone() {
                paths.push(bundle);
            }
            if state.delete_models {
                for model in &state.models {
                    paths.push(model.dir.clone());
                    paths.extend(model.exclusive_blobs.iter().cloned());
                }
            }
            self.uninstall = None;
            let _ = crate::uninstall::spawn_removal(&paths);
            self.quit = true;
        }
    }

    fn update_button(&mut self, ui: &mut egui::Ui) {
        let mut check = false;
        let mut download = None;
        let mut install = false;
        match &self.update {
            UpdateState::Idle => {
                if ui
                    .small_button("Check for updates")
                    .on_hover_text("Looks for a newer version")
                    .clicked()
                {
                    check = true;
                }
            }
            UpdateState::Checking => {
                ui.add_enabled(
                    false,
                    egui::Button::new(egui::RichText::new("Checking…").small()),
                );
            }
            UpdateState::Latest => {
                ui.label(egui::RichText::new("Up to date").small().weak());
            }
            UpdateState::Available(release) => {
                let label = if cfg!(target_os = "macos") {
                    format!("Update to {}", release.version)
                } else {
                    format!("Download {}", release.version)
                };
                if ui.button(label).clicked() {
                    if cfg!(target_os = "macos") {
                        download = Some(release.clone());
                    } else {
                        crate::updates::open_page(&release.page);
                    }
                }
            }
            UpdateState::Downloading(release) => {
                ui.add_enabled(
                    false,
                    egui::Button::new(format!("Downloading {}…", release.version)),
                );
            }
            UpdateState::Ready(_, version) => {
                if ui
                    .button(format!("Restart to update to {version}"))
                    .clicked()
                {
                    install = true;
                }
            }
            UpdateState::Failed => {
                if ui
                    .small_button("Update check failed")
                    .on_hover_text("No answer from the release server. Try again later.")
                    .clicked()
                {
                    check = true;
                }
            }
        }

        if check {
            self.start_check();
        }
        if let Some(release) = download {
            self.start_download(release);
        }
        if install {
            let archive = match &self.update {
                UpdateState::Ready(path, _) => Some(path.clone()),
                _ => None,
            };
            if let Some(archive) = archive {
                match crate::updates::apply(&archive) {
                    Ok(()) => self.quit = true,
                    Err(err) => {
                        eprintln!("update install failed: {err}");
                        self.update = UpdateState::Failed;
                    }
                }
            }
        }
    }

    fn start_check(&mut self) {
        if matches!(
            self.update,
            UpdateState::Checking | UpdateState::Downloading(_)
        ) {
            return;
        }
        self.update = UpdateState::Checking;
        let tx = self.update_tx.clone();
        std::thread::spawn(move || {
            let result = crate::updates::check().map_err(|err| err.to_string());
            if result.is_ok() {
                mark_update_checked();
            }
            let _ = tx.send(UpdateMsg::Checked(result));
        });
    }

    fn start_download(&mut self, release: crate::updates::Release) {
        self.update = UpdateState::Downloading(release.clone());
        let tx = self.update_tx.clone();
        std::thread::spawn(move || {
            let version = release.version.clone();
            let result = crate::updates::download(&release).map_err(|err| err.to_string());
            let _ = tx.send(UpdateMsg::Downloaded(result, version));
        });
    }

    fn poll_updates(&mut self) {
        self.pump_updates();
        self.auto_update();
    }

    fn pump_updates(&mut self) {
        while let Ok(message) = self.update_rx.try_recv() {
            self.update = match message {
                UpdateMsg::Checked(Ok(Some(release))) => UpdateState::Available(release),
                UpdateMsg::Checked(Ok(None)) => UpdateState::Latest,
                UpdateMsg::Checked(Err(err)) => {
                    eprintln!("update check failed: {err}");
                    UpdateState::Failed
                }
                UpdateMsg::Downloaded(Ok(archive), version) => UpdateState::Ready(archive, version),
                UpdateMsg::Downloaded(Err(err), _) => {
                    eprintln!("update download failed: {err}");
                    UpdateState::Failed
                }
            };
        }
    }

    /// Drives the whole flow when no one can click: used to exercise the swap
    /// against a real release.
    fn auto_update(&mut self) {
        if std::env::var("STT_BRIDGE_AUTO_UPDATE").is_err() {
            return;
        }
        enum Step {
            Download(crate::updates::Release),
            Install(std::path::PathBuf),
        }
        let step = match &self.update {
            UpdateState::Available(release) => Some(Step::Download(release.clone())),
            UpdateState::Ready(path, _) => Some(Step::Install(path.clone())),
            _ => None,
        };
        match step {
            Some(Step::Download(release)) => self.start_download(release),
            Some(Step::Install(archive)) => {
                let applied = crate::updates::apply(&archive).is_ok();
                self.quit = self.quit || applied;
            }
            None => {}
        }
    }

    fn footer(&mut self, ui: &mut egui::Ui) {
        if let Some(error) = &self.form_error {
            ui.colored_label(egui::Color32::from_rgb(220, 90, 80), error);
        }
        ui.horizontal(|ui| {
            if ui
                .add_enabled(self.dirty, egui::Button::new("Apply & restart"))
                .clicked()
            {
                self.apply();
            }
            if self.status.running {
                if ui.button("Stop").clicked() {
                    self.sup.send(Cmd::Stop);
                }
            } else if ui.button("Start").clicked() {
                self.sup.send(Cmd::Start(self.config.clone()));
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Quit").clicked() {
                    self.quit = true;
                }
            });
        });
    }

    // ---- layouts --------------------------------------------------------

    fn layout_sections(&mut self, ui: &mut egui::Ui) {
        egui::Panel::top("header")
            .frame(egui::Frame::new().inner_margin(egui::Margin::symmetric(14, 10)))
            .show(ui, |ui| self.header(ui));

        egui::Panel::bottom("footer")
            .frame(egui::Frame::new().inner_margin(egui::Margin::symmetric(14, 10)))
            .show(ui, |ui| self.footer(ui));

        if self.show_logs {
            egui::Panel::bottom("logs")
                .resizable(true)
                .size_range(140.0..=360.0)
                .frame(egui::Frame::new().inner_margin(egui::Margin::symmetric(14, 8)))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Open file").clicked() {
                                open_path(&supervisor::log_path());
                            }
                        });
                    });
                    self.logs_block(ui);
                });
        }

        egui::CentralPanel::default()
            .frame(egui::Frame::new().inner_margin(egui::Margin::symmetric(14, 6)))
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        card(ui, |ui| self.server_block(ui));
                        ui.add_space(10.0);
                        card(ui, |ui| self.model_block(ui));
                        ui.add_space(14.0);
                        self.behaviour_block(ui);
                        ui.add_space(16.0);
                        self.uninstall_block(ui);
                        ui.add_space(8.0);
                    });
            });
    }
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if ctx.input(|i| i.viewport().close_requested()) {
            // Without a tray icon a hidden window would strand the app.
            if self.quit || self.tray.is_none() {
                self.quit = true;
                return;
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
        }

        self.handle_actions(ctx);
        self.poll_updates();
        if self.quit {
            self.sup.shutdown();
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }

        self.status = self.sup.status();
        let (line, _color) = self.status();
        if let Some(tray) = &self.tray {
            tray.update(&line, &self.config.model);
        }
        ctx.request_repaint_after(Duration::from_millis(1000));
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        if self.start_hidden {
            self.start_hidden = false;
            if self.snapshot.is_none() {
                ui.ctx()
                    .send_viewport_cmd(egui::ViewportCommand::Visible(false));
            }
        }
        self.snapshot_tick(ui.ctx());
        if self.snapshot.is_some() && std::env::var("STT_BRIDGE_SHOW_LOGS").is_ok() {
            self.show_logs = true;
        }
        // Keeps the dialog reachable from a snapshot run, where nothing can be clicked.
        if self.snapshot.is_some()
            && std::env::var("STT_BRIDGE_SHOW_UNINSTALL").is_ok()
            && self.uninstall.is_none()
        {
            self.open_uninstall();
        }
        ui.painter()
            .rect_filled(ui.max_rect(), 0.0, ui.visuals().panel_fill);

        self.layout_sections(ui);
        self.uninstall_dialog(ui.ctx());

        self.mark_dirty();
    }
}

fn card(ui: &mut egui::Ui, contents: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new()
        .fill(ui.visuals().faint_bg_color)
        .stroke(ui.visuals().widgets.noninteractive.bg_stroke)
        .corner_radius(10.0)
        .inner_margin(egui::Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            contents(ui)
        });
}

fn section_label(ui: &mut egui::Ui, text: &str) {
    ui.label(
        egui::RichText::new(text.to_uppercase())
            .small()
            .strong()
            .color(ui.visuals().weak_text_color()),
    );
    ui.add_space(4.0);
}

fn write_png(path: &std::path::Path, image: &egui::ColorImage) -> anyhow::Result<()> {
    let file = std::fs::File::create(path)?;
    let [width, height] = image.resolution();
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), width as u32, height as u32);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    let mut raw = Vec::with_capacity(image.pixels().len() * 4);
    for pixel in image.pixels() {
        raw.extend_from_slice(&pixel.to_array());
    }
    writer.write_image_data(&raw)?;
    Ok(())
}

fn warm_label(mode: &str) -> &'static str {
    match mode {
        "process" => "while an app runs",
        "sqlite" => "while a database changes",
        _ => "never",
    }
}

pub fn copy_to_clipboard(text: &str) {
    #[cfg(target_os = "macos")]
    let candidates: &[(&str, &[&str])] = &[("pbcopy", &[])];
    #[cfg(not(target_os = "macos"))]
    let candidates: &[(&str, &[&str])] =
        &[("wl-copy", &[]), ("xclip", &["-selection", "clipboard"])];

    for (program, args) in candidates {
        if let Ok(mut child) = std::process::Command::new(program)
            .args(*args)
            .stdin(std::process::Stdio::piped())
            .spawn()
        {
            use std::io::Write;
            if let Some(stdin) = child.stdin.as_mut() {
                let _ = stdin.write_all(text.as_bytes());
            }
            let _ = child.wait();
            return;
        }
    }
}

pub fn open_path(path: &std::path::Path) {
    #[cfg(target_os = "macos")]
    let program = "open";
    #[cfg(not(target_os = "macos"))]
    let program = "xdg-open";
    let _ = std::process::Command::new(program).arg(path).spawn();
}

fn update_stamp_path() -> std::path::PathBuf {
    data_dir().join("update-check")
}

fn update_check_due() -> bool {
    let Ok(raw) = std::fs::read_to_string(update_stamp_path()) else {
        return true;
    };
    let Ok(last) = raw.trim().parse::<u64>() else {
        return true;
    };
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0);
    now.saturating_sub(last) > 24 * 60 * 60
}

fn mark_update_checked() {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0);
    let _ = std::fs::write(update_stamp_path(), now.to_string());
}
