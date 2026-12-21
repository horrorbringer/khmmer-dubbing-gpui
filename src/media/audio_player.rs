use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use gstreamer as gst;
use gstreamer::prelude::*;

use crate::media::video_player::{file_path_to_uri, init_gstreamer};

pub struct AudioPreviewPlayer {
    pipeline: Option<gst::Element>,
    playing: Arc<AtomicBool>,
    rate: f64,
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
            rate: 1.0,
        }
    }

    pub fn stop(&mut self) {
        if let Some(pipe) = self.pipeline.take() {
            let _ = pipe.set_state(gst::State::Null);
        }
        self.playing.store(false, Ordering::Release);
    }

    pub fn play(&mut self, path: &str) -> Result<(), String> {
        self.play_from_with_rate(path, 0.0, 1.0)
    }

    pub fn play_from_with_rate(
        &mut self,
        path: &str,
        start_sec: f64,
        rate: f64,
    ) -> Result<(), String> {
        self.prepare_from_with_rate(path, start_sec, rate)?;
        self.start_prepared()
    }

    /// Preroll and accurately seek the audio preview pipeline while paused so
    /// video and audio can transition to `Playing` at the exact same instant.
    pub fn prepare_from_with_rate(
        &mut self,
        path: &str,
        start_sec: f64,
        rate: f64,
    ) -> Result<(), String> {
        init_gstreamer()?;
        self.stop();

        let p = Path::new(path);
        if !p.is_file() {
            return Err(format!("Audio file not found: {path}"));
        }
        let abs = p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
        let uri = file_path_to_uri(&abs);
        let clamped_rate = rate.clamp(0.25, 4.0);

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
            .set_state(gst::State::Paused)
            .map_err(|e| format!("Failed to prepare audio preview: {e}"))?;
        let _ = playbin.state(gst::ClockTime::from_mseconds(400));

        if start_sec > 0.01 || (clamped_rate - 1.0).abs() > 0.01 {
            let pos = gst::ClockTime::from_nseconds((start_sec.max(0.0) * 1_000_000_000.0) as u64);
            let _ = playbin.seek(
                clamped_rate,
                gst::SeekFlags::FLUSH | gst::SeekFlags::ACCURATE,
                gst::SeekType::Set,
                pos,
                gst::SeekType::None,
                gst::ClockTime::NONE,
            );
            let _ = playbin.state(gst::ClockTime::from_mseconds(250));
        }

        self.rate = clamped_rate;
        self.pipeline = Some(playbin);
        Ok(())
    }

    pub fn start_prepared(&mut self) -> Result<(), String> {
        let Some(playbin) = &self.pipeline else {
            return Err("Audio preview pipeline is not prepared.".to_string());
        };
        playbin
            .set_state(gst::State::Playing)
            .map_err(|e| format!("Failed to play audio preview: {e}"))?;
        self.playing.store(true, Ordering::Release);
        Ok(())
    }

    pub fn seek(&mut self, seconds: f64) {
        if let Some(pipe) = &self.pipeline {
            let pos = gst::ClockTime::from_nseconds((seconds.max(0.0) * 1_000_000_000.0) as u64);
            let _ = pipe.seek(
                self.rate,
                gst::SeekFlags::FLUSH | gst::SeekFlags::ACCURATE,
                gst::SeekType::Set,
                pos,
                gst::SeekType::None,
                gst::ClockTime::NONE,
            );
        }
    }

    pub fn set_rate(&mut self, rate: f64) {
        self.rate = rate.clamp(0.25, 4.0);
        if let Some(pos) = self.position() {
            self.seek(pos);
        }
    }

    pub fn position(&self) -> Option<f64> {
        let pipe = self.pipeline.as_ref()?;
        let pos = pipe.query_position::<gst::ClockTime>()?;
        Some(pos.nseconds() as f64 / 1_000_000_000.0)
    }

    pub fn set_paused(&mut self, paused: bool) {
        if let Some(pipe) = &self.pipeline {
            let target = if paused {
                gst::State::Paused
            } else {
                gst::State::Playing
            };
            let _ = pipe.set_state(target);
        }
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
