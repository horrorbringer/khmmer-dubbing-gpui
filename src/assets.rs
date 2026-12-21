use std::borrow::Cow;

use gpui_kit::{App, AssetSource, Result, SharedString};

pub const STUDIO_LOGO_PATH: &str = "icons/studio_logo.svg";
const STUDIO_LOGO_SVG: &[u8] = include_bytes!("../assets/icons/logo.svg");
const KANTUMRUY_PRO_TTF: &[u8] = include_bytes!("../assets/fonts/KantumruyPro.ttf");

/// Application asset source combining embedded Studio SVG icons with GPUI Kit's
/// full Lucide icon bundle.
pub struct StudioAssets;

impl AssetSource for StudioAssets {
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        if path == STUDIO_LOGO_PATH {
            return Ok(Some(Cow::Borrowed(STUDIO_LOGO_SVG)));
        }
        gpui_kit::assets::AllAssets.load(path)
    }

    fn list(&self, path: &str) -> Result<Vec<SharedString>> {
        let mut items = gpui_kit::assets::AllAssets.list(path)?;
        if STUDIO_LOGO_PATH.starts_with(path) {
            items.push(STUDIO_LOGO_PATH.into());
        }
        Ok(items)
    }
}

/// Register the bundled Kantumruy Pro Khmer font into GPUI's text system so
/// Khmer script ligatures and diacritics render crisply on every OS.
pub fn register_embedded_fonts(cx: &App) {
    let _ = cx
        .text_system()
        .add_fonts(vec![Cow::Borrowed(KANTUMRUY_PRO_TTF)]);
}
