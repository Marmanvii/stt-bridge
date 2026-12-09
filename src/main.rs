mod app;
mod config;
mod supervisor;
mod tray;
mod uninstall;
mod updates;

use anyhow::Context;
use eframe::egui;

fn main() -> anyhow::Result<()> {
    // First run: nobody knows the tray icon exists yet, so open the window.
    let first_run = !config::Config::config_path().exists();
    let visible = first_run || std::env::var("STT_BRIDGE_TRAY_VISIBLE").is_ok();

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([620.0, 640.0])
            .with_min_inner_size([520.0, 420.0])
            .with_title("STT Bridge")
            .with_visible(visible),
        ..Default::default()
    };

    eframe::run_native(
        "STT Bridge",
        options,
        Box::new(|cc| Ok(Box::new(app::App::new(cc)))),
    )
    .map_err(|err| anyhow::anyhow!("{err}"))
    .context("failed to start the UI")?;

    Ok(())
}
