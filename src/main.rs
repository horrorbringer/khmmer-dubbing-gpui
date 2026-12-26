#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod assets;
mod backend;
mod media;
mod models;
mod theme;
mod ui;

use gpui_kit::component::Root;
use gpui_kit::*;

use crate::assets::{register_embedded_fonts, StudioAssets};
use crate::ui::{
    CloseOverlay, FocusSearch, JumpNextWarning, NextLine, PlayPause, PrevLine, PreviewActiveLine,
    RedoEdit, SeekBack, SeekForward, StudioApp, UndoEdit,
};

fn main() {
    if std::env::args().any(|arg| arg == "--verify-gstreamer") {
        match media::verify_gstreamer_runtime() {
            Ok(summary) => {
                println!("{summary}");
                std::process::exit(0);
            }
            Err(err) => {
                eprintln!("{err}");
                std::process::exit(1);
            }
        }
    }

    backend::cleanup_stale_update_backup();
    let _ = media::init_gstreamer();

    gpui_kit::application()
        .with_assets(StudioAssets)
        .run(|cx: &mut App| {
            gpui_kit::init(cx);
            register_embedded_fonts(cx);

            cx.bind_keys([
                KeyBinding::new("space", PlayPause, Some("Studio")),
                KeyBinding::new("ctrl-z", UndoEdit, Some("Studio")),
                KeyBinding::new("cmd-z", UndoEdit, Some("Studio")),
                KeyBinding::new("ctrl-y", RedoEdit, Some("Studio")),
                KeyBinding::new("ctrl-shift-z", RedoEdit, Some("Studio")),
                KeyBinding::new("cmd-shift-z", RedoEdit, Some("Studio")),
                KeyBinding::new("alt-w", JumpNextWarning, Some("Studio")),
                KeyBinding::new("alt-up", PrevLine, Some("Studio")),
                KeyBinding::new("alt-down", NextLine, Some("Studio")),
                KeyBinding::new("alt-left", SeekBack, Some("Studio")),
                KeyBinding::new("alt-right", SeekForward, Some("Studio")),
                KeyBinding::new("ctrl-enter", PreviewActiveLine, Some("Studio")),
                KeyBinding::new("cmd-enter", PreviewActiveLine, Some("Studio")),
                KeyBinding::new("ctrl-f", FocusSearch, Some("Studio")),
                KeyBinding::new("cmd-f", FocusSearch, Some("Studio")),
                KeyBinding::new("escape", CloseOverlay, Some("Studio")),
            ]);

            let bounds = Bounds::centered(None, size(px(1380.0), px(860.0)), cx);
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                window_min_size: Some(size(px(960.0), px(620.0))),
                titlebar: Some(TitlebarOptions {
                    title: Some("Khmer Dub Studio".into()),
                    ..Default::default()
                }),
                ..Default::default()
            };

            gpui_kit::open_window(options, cx, |window, cx| {
                let view = cx.new(|cx| StudioApp::new(window, cx));
                cx.new(|cx| Root::new(view, window, cx))
            })
            .detach_and_log_err(cx);
        });
}
