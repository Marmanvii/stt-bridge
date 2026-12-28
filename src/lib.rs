//! Headless engine core and desktop app for STT Bridge.
//!
//! The `app` feature (enabled by default) adds the egui window, tray, updates
//! and uninstall flow. Depend with `default-features = false` to use only the
//! config, model registry and native server supervisor.

#[cfg(feature = "app")]
pub mod app;
pub mod config;
pub mod rust_asr;
pub mod supervisor;
pub mod tinyasr;
#[cfg(feature = "app")]
pub mod tray;
pub mod uninstall;
#[cfg(feature = "app")]
pub mod updates;
