mod app;
mod config;
mod supervisor;
mod tray;

use anyhow::Context;
use eframe::egui;

fn main() -> anyhow::Result<()> {
    // First run: nobody knows the tray icon exists yet, so open the window.
    let first_run = !config::Config::config_path().exists();
    let visible = first_run || std::env::var("COHERE_STT_TRAY_VISIBLE").is_ok();

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([560.0, 620.0])
            .with_min_inner_size([480.0, 420.0])
            .with_title("Cohere STT")
            .with_visible(visible),
        ..Default::default()
    };

    eframe::run_native(
        "Cohere STT",
        options,
        Box::new(|cc| Ok(Box::new(app::App::new(cc)))),
    )
    .map_err(|err| anyhow::anyhow!("{err}"))
    .context("failed to start the UI")?;

    Ok(())
}
