use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use gstreamer as gst;
use gstreamer::prelude::*;

use crate::media::video_player::{file_path_to_uri, init_gstreamer};

pub struct AudioPreviewPlayer {
    pipeline: Option<gst::Element>,
    playing: Arc<AtomicBool>,
}

impl Default for AudioPreviewPlayer {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioPreviewPlayer {
    pub fn new() -> Self {
        Self {
            pipeline: None,
            playing: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn stop(&mut self) {
        if let Some(pipe) = self.pipeline.take() {
            let _ = pipe.set_state(gst::State::Null);
        }
        self.playing.store(false, Ordering::Release);
    }

    pub fn play(&mut self, path: &str) -> Result<(), String> {
        init_gstreamer()?;
        self.stop();

        let p = Path::new(path);
        if !p.is_file() {
            return Err(format!("Audio file not found: {path}"));
        }
        let abs = p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
        let uri = file_path_to_uri(&abs);

        let playbin = gst::ElementFactory::make("playbin3")
            .build()
            .or_else(|_| gst::ElementFactory::make("playbin").build())
            .map_err(|e| format!("Failed to create audio playbin: {e}"))?;
        playbin.set_property("uri", &uri);

        if let Some(bus) = playbin.bus() {
            let playing_flag = Arc::clone(&self.playing);
            bus.set_sync_handler(move |_, msg| {
                match msg.view() {
                    gst::MessageView::Eos(_) | gst::MessageView::Error(_) => {
                        playing_flag.store(false, Ordering::Release);
                    }
                    _ => {}
                }
                gst::BusSyncReply::Drop
            });
        }

        playbin
            .set_state(gst::State::Playing)
            .map_err(|e| format!("Failed to play audio preview: {e}"))?;
        self.playing.store(true, Ordering::Release);
        self.pipeline = Some(playbin);
        Ok(())
    }

    pub fn is_playing(&self) -> bool {
        self.playing.load(Ordering::Acquire)
    }
}

impl Drop for AudioPreviewPlayer {
    fn drop(&mut self) {
        self.stop();
    }
}
