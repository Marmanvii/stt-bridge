//! System-tray integration.
//!
//! macOS: `tray-icon` + a `muda` menu (status, open, copy endpoint, restart, quit).
//! Linux/BSD: `tray-icon` over StatusNotifier; the menu is optional there, so a
//! click opens the settings window and Quit lives in that window.

use crate::app::Action;
use std::sync::mpsc::Sender;

const ICON_PNG: &[u8] = include_bytes!("../assets/tray.png");

pub struct Tray {
    #[cfg(target_os = "macos")]
    icon: tray_icon::TrayIcon,
    #[cfg(target_os = "macos")]
    status_item: muda::MenuItem,
    #[cfg(target_os = "macos")]
    model_item: muda::MenuItem,
    #[cfg(not(target_os = "macos"))]
    _icon: tray_icon::TrayIcon,
}

fn load_icon() -> anyhow::Result<tray_icon::Icon> {
    let decoder = png::Decoder::new(std::io::Cursor::new(ICON_PNG));
    let mut reader = decoder.read_info()?;
    let mut buffer = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buffer)?;
    buffer.truncate(info.buffer_size());
    tray_icon::Icon::from_rgba(buffer, info.width, info.height)
        .map_err(|err| anyhow::anyhow!("bad icon: {err}"))
}

impl Tray {
    pub fn new(tx: Sender<Action>) -> anyhow::Result<Self> {
        let icon = load_icon()?;
        let click_tx = tx.clone();

        #[cfg(target_os = "macos")]
        {
            use muda::{Menu, MenuItem, PredefinedMenuItem};

            let menu = Menu::new();
            let status_item = MenuItem::with_id("status", "Starting…", false, None);
            let model_item = MenuItem::with_id("model", "", false, None);
            let open = MenuItem::with_id("open", "Open settings", true, None);
            let copy = MenuItem::with_id("copy", "Copy endpoint", true, None);
            let restart = MenuItem::with_id("restart", "Restart bridge", true, None);
            let uninstall = MenuItem::with_id("uninstall", "Uninstall…", true, None);
            let quit = MenuItem::with_id("quit", "Quit STT Bridge", true, None);
            menu.append_items(&[
                &status_item,
                &model_item,
                &PredefinedMenuItem::separator(),
                &open,
                &copy,
                &restart,
                &PredefinedMenuItem::separator(),
                &uninstall,
                &quit,
            ])?;

            let menu_tx = tx.clone();
            muda::MenuEvent::set_event_handler(Some(std::sync::Arc::new(
                move |event: muda::MenuEvent| {
                    let action = match event.id().0.as_str() {
                        "open" => Some(Action::Open),
                        "copy" => Some(Action::CopyEndpoint),
                        "restart" => Some(Action::Restart),
                        "uninstall" => Some(Action::Uninstall),
                        "quit" => Some(Action::Quit),
                        _ => None,
                    };
                    if let Some(action) = action {
                        let _ = menu_tx.send(action);
                    }
                },
            )));

            tray_icon::TrayIconEvent::set_event_handler(Some(move |event| {
                if let tray_icon::TrayIconEvent::Click {
                    button,
                    button_state,
                    ..
                } = event
                {
                    if matches!(button_state, tray_icon::MouseButtonState::Up) {
                        let _ = click_tx.send(Action::Open);
                    }
                    let _ = button;
                }
            }));

            let icon = tray_icon::TrayIconBuilder::new()
                .with_icon_templated(icon)
                .with_tooltip("STT Bridge")
                .with_menu(Box::new(menu))
                .with_menu_on_left_click(false)
                .build()?;

            Ok(Self {
                icon,
                status_item,
                model_item,
            })
        }

        #[cfg(not(target_os = "macos"))]
        {
            tray_icon::TrayIconEvent::set_event_handler(Some(move |event| {
                if let tray_icon::TrayIconEvent::Click { .. } = event {
                    let _ = click_tx.send(Action::Open);
                }
            }));
            let icon = tray_icon::TrayIconBuilder::new()
                .with_icon(icon)
                .with_tooltip("STT Bridge")
                .build()?;
            Ok(Self { _icon: icon })
        }
    }

    pub fn update(&self, status: &str, model: &str) {
        #[cfg(target_os = "macos")]
        {
            self.status_item.set_text(status);
            self.model_item.set_text(model);
            let _ = self
                .icon
                .set_tooltip(Some(format!("STT Bridge — {status}")));
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (status, model);
            let _ = self
                ._icon
                .set_tooltip(Some(format!("STT Bridge — {status}")));
        }
    }
}
