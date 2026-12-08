use crate::config::{data_dir, normalize_model, registry, Config, ModelEntry};
use eframe::egui;
use crate::supervisor::{self, Cmd, Status, Supervisor};
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
pub enum Action {
    Open,
    Restart,
    CopyEndpoint,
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

        let (tx, actions) = std::sync::mpsc::channel();
        let tray = match crate::tray::Tray::new(tx) {
            Ok(tray) => Some(tray),
            Err(err) => {
                eprintln!("tray unavailable: {err:#}");
                None
            }
        };

        Self {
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
        }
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
            || self.draft.start_on_launch != self.config.start_on_launch;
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
                Action::Quit => self.quit = true,
            }
        }
    }

    /// Debug helper: `STT_BRIDGE_TRAY_SNAPSHOT=/tmp/shot.png` renders the window
    /// once, writes it to disk and quits. Used for headless visual checks.
    fn snapshot_tick(&mut self, ctx: &egui::Context) {
        let Some(path) = self.snapshot.clone() else { return };
        self.snapshot_frames += 1;
        if !self.snapshot_taken {
            if self.snapshot_frames > 45 {
                let slot = self.snapshot_image.clone();
                let callback = egui::ScreenshotCallback::new(move |image: std::sync::Arc<egui::ColorImage>| {
                    if let Ok(mut guard) = slot.lock() {
                        *guard = Some((*image).clone());
                    }
                });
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

    fn status_line(&self) -> (String, egui::Color32) {
        if let Some(err) = &self.status.error {
            return (format!("Error — {err}"), egui::Color32::from_rgb(220, 90, 80));
        }
        if !self.status.running {
            return (self.status.phase.clone(), egui::Color32::GRAY);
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
        if self.quit {
            self.sup.shutdown();
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }

        self.status = self.sup.status();
        let (line, _color) = self.status_line();
        if let Some(tray) = &self.tray {
            tray.update(&line, &self.config.model);
        }
        ctx.request_repaint_after(Duration::from_millis(1000));
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        if self.start_hidden {
            self.start_hidden = false;
            if self.snapshot.is_none() {
                ui.ctx().send_viewport_cmd(egui::ViewportCommand::Visible(false));
            }
        }
        self.snapshot_tick(ui.ctx());
        ui.painter().rect_filled(ui.max_rect(), 0.0, ui.visuals().panel_fill);
        let (line, color) = self.status_line();
        egui::Frame::central_panel(ui.style()).show(ui, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.heading("STT Bridge");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Quit").clicked() {
                        self.quit = true;
                    }
                });
            });
            ui.label(egui::RichText::new(line).color(color).small());
            if let Some(capabilities) = &self.status.capabilities {
                ui.label(
                    egui::RichText::new(format!("detected: {capabilities}"))
                        .small()
                        .weak(),
                );
            }
            ui.add_space(10.0);

            ui.group(|ui| {
                ui.label(egui::RichText::new("Compatible base URL").strong());
                ui.horizontal(|ui| {
                    ui.monospace(self.config.endpoint());
                    let copied = self
                        .copied_until
                        .map(|t| t > Instant::now())
                        .unwrap_or(false);
                    let label = if copied { "Copied" } else { "Copy" };
                    if ui.button(label).clicked() {
                        copy_to_clipboard(&self.config.endpoint());
                        self.copied_until = Some(Instant::now() + Duration::from_secs(2));
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    for (enabled, label) in [
                        (self.config.api.deepgram, "POST /v1/listen"),
                        (self.config.api.openai, "POST /v1/audio/transcriptions"),
                    ] {
                        let text = if enabled {
                            egui::RichText::new(label).small()
                        } else {
                            egui::RichText::new(format!("{label} (off)")).small().weak()
                        };
                        ui.label(text);
                    }
                });
            });

            ui.add_space(10.0);
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("API flavors").strong());
                ui.checkbox(&mut self.draft.api.deepgram, "Deepgram");
                ui.checkbox(&mut self.draft.api.openai, "OpenAI");
            });

            ui.add_space(12.0);
            ui.label(egui::RichText::new("Model").strong());
            let selected = self
                .models
                .iter()
                .find(|entry| entry.id == self.draft.model)
                .map(|entry| format!("{} — {}", entry.label, entry.size))
                .unwrap_or_else(|| "Custom".to_string());
            egui::ComboBox::from_id_salt("registry")
                .width(ui.available_width() - 8.0)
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
            ui.add_space(4.0);
            ui.add(
                egui::TextEdit::singleline(&mut self.draft.model)
                    .hint_text("repo id, huggingface.co link, or local path")
                    .desired_width(f32::INFINITY),
            );
            if let Some(entry) = self.models.iter().find(|entry| entry.id == self.draft.model) {
                if !entry.tags.is_empty() {
                    ui.label(
                        egui::RichText::new(entry.tags.join(" · ")).small().weak(),
                    );
                }
                if !entry.note.is_empty() {
                    ui.label(egui::RichText::new(&entry.note).small().weak());
                }
            } else {
                ui.label(
                    egui::RichText::new(
                        "Unlisted checkpoint: accepted, capabilities are probed when it loads.",
                    )
                    .small()
                    .weak(),
                );
            }

            ui.add_space(10.0);
            ui.collapsing("Advanced", |ui| {
                egui::Grid::new("advanced")
                    .num_columns(2)
                    .spacing([12.0, 6.0])
                    .show(ui, |ui| {
                        ui.label("Port");
                        ui.add(egui::DragValue::new(&mut self.draft.port).range(1024..=65535));
                        ui.end_row();

                        ui.label("Release weights after");
                        ui.add(
                            egui::DragValue::new(&mut self.draft.idle_secs)
                                .range(30..=7200)
                                .suffix(" s"),
                        );
                        ui.end_row();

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

                        ui.label("Warm the model");
                        ui.horizontal(|ui| {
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
                        });
                        ui.end_row();

                        if self.draft.warm.mode == "none" && crate::config::anarlog_installed() {
                            ui.label("");
                            ui.label(
                                egui::RichText::new(
                                    "Anarlog found. Switching to 'while a database changes' pre-loads the model only while a meeting records.",
                                )
                                .small()
                                .weak(),
                            );
                            ui.end_row();
                        }

                        if self.draft.warm.mode == "sqlite" {
                            if self.draft.warm.target.is_empty() {
                                self.draft.warm.target = crate::config::default_anarlog_db();
                            }
                            if self.draft.warm.query.is_empty() {
                                self.draft.warm.query =
                                    crate::config::WARM_QUERY_ANARLOG.to_string();
                            }
                            ui.label("");
                            ui.label(
                                egui::RichText::new(
                                    "macOS asks once for access to that database. Deny it and the model simply loads on demand.",
                                )
                                .small()
                                .weak(),
                            );
                            ui.end_row();
                        }

                        if self.draft.warm.mode != "none" {
                            ui.label(match self.draft.warm.mode.as_str() {
                                "process" => "App names",
                                _ => "Database",
                            });
                            ui.add(
                                egui::TextEdit::singleline(&mut self.draft.warm.target)
                                    .hint_text(match self.draft.warm.mode.as_str() {
                                        "process" => "Anarlog, hyprnote",
                                        _ => "/path/to/app.db",
                                    })
                                    .desired_width(260.0),
                            );
                            ui.end_row();
                        }

                        if self.draft.warm.mode == "none" && crate::config::anarlog_installed() {
                            ui.label("");
                            ui.label(
                                egui::RichText::new(
                                    "Anarlog found. Switching to 'while a database changes' pre-loads the model only while a meeting records.",
                                )
                                .small()
                                .weak(),
                            );
                            ui.end_row();
                        }

                        if self.draft.warm.mode == "sqlite" {
                            ui.label("Active query");
                            ui.add(
                                egui::TextEdit::singleline(&mut self.draft.warm.query)
                                    .hint_text("empty = database written to recently")
                                    .desired_width(260.0),
                            );
                            ui.end_row();
                        }

                        ui.label("Start bridge on launch");
                        ui.checkbox(&mut self.draft.start_on_launch, "");
                        ui.end_row();
                    });
            });

            self.mark_dirty();
            if let Some(error) = &self.form_error {
                ui.add_space(4.0);
                ui.colored_label(
                    egui::Color32::from_rgb(220, 90, 80),
                    egui::RichText::new(error).small(),
                );
            }
            ui.add_space(10.0);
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
                if ui.button("Logs").clicked() {
                    self.show_logs = !self.show_logs;
                }
                if ui.button("Open log file").clicked() {
                    open_path(&supervisor::log_path());
                }
                if ui.button("Support folder").clicked() {
                    open_path(&data_dir());
                }
            });

            if self.show_logs {
                ui.add_space(8.0);
                egui::ScrollArea::vertical()
                    .max_height(150.0)
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        for line in self.status.log.iter().rev().take(120).rev() {
                            ui.monospace(egui::RichText::new(line).small());
                        }
                    });
            }
        });
    }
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
    let candidates: &[(&str, &[&str])] = &[("wl-copy", &[]), ("xclip", &["-selection", "clipboard"])];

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
