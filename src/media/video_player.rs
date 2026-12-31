use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use gpui_kit::RenderImage;
use gstreamer as gst;
use gstreamer::prelude::*;
use gstreamer_app as gst_app;
use gstreamer_video as gst_video;
use image::{Frame, RgbaImage};
use parking_lot::Mutex;
use smallvec::smallvec;

static GST_INIT: std::sync::Once = std::sync::Once::new();

/// Configure GStreamer environment variables when the app ships with bundled
/// GStreamer plugins alongside the executable (e.g., Windows release archives).
fn configure_bundled_gstreamer_env() {
    let Ok(exe_path) = std::env::current_exe() else {
        return;
    };
    let Some(exe_dir) = exe_path.parent() else {
        return;
    };

    let plugin_dir = [
        exe_dir.join("lib").join("gstreamer-1.0"),
        exe_dir.join("gstreamer").join("lib").join("gstreamer-1.0"),
    ]
    .into_iter()
    .find(|dir| dir.is_dir());

    let Some(plugin_dir) = plugin_dir else {
        return;
    };

    let scanner_name = if cfg!(target_os = "windows") {
        "gst-plugin-scanner.exe"
    } else {
        "gst-plugin-scanner"
    };
    let scanner_path = [
        exe_dir
            .join("libexec")
            .join("gstreamer-1.0")
            .join(scanner_name),
        exe_dir
            .join("gstreamer")
            .join("libexec")
            .join("gstreamer-1.0")
            .join(scanner_name),
    ]
    .into_iter()
    .find(|path| path.is_file());

    let gio_modules_dir = [
        exe_dir.join("lib").join("gio").join("modules"),
        exe_dir
            .join("gstreamer")
            .join("lib")
            .join("gio")
            .join("modules"),
    ]
    .into_iter()
    .find(|dir| dir.is_dir());

    let registry_path: Option<PathBuf> = crate::backend::app_local_data_dir().map(|dir| {
        let _ = std::fs::create_dir_all(&dir);
        dir.join("gstreamer-registry-1.0.bin")
    });

    // SAFETY: Invoked once via `GST_INIT.call_once` at the very start of `main()`
    // before GPUI or worker threads are spawned.
    unsafe {
        // On Windows, prepend the executable directory to PATH so child helpers
        // such as `libexec\gstreamer-1.0\gst-plugin-scanner.exe` and dynamically
        // loaded plugins always find our bundled GStreamer and MSVC CRT DLLs
        // regardless of the current working directory.
        #[cfg(target_os = "windows")]
        {
            let current_path = std::env::var_os("PATH").unwrap_or_default();
            let already_first = std::env::split_paths(&current_path)
                .next()
                .is_some_and(|p| p == exe_dir);
            if !already_first {
                let mut paths = vec![exe_dir.to_path_buf()];
                paths.extend(std::env::split_paths(&current_path));
                if let Ok(joined) = std::env::join_paths(paths) {
                    std::env::set_var("PATH", joined);
                }
            }
        }

        // Point GStreamer exclusively to the bundled plugins so an unrelated or
        // mismatched system GStreamer installation cannot crash plugin loading.
        if std::env::var_os("GST_PLUGIN_SYSTEM_PATH_1_0").is_none() {
            std::env::set_var("GST_PLUGIN_SYSTEM_PATH_1_0", &plugin_dir);
        }
        if std::env::var_os("GST_PLUGIN_SYSTEM_PATH").is_none() {
            std::env::set_var("GST_PLUGIN_SYSTEM_PATH", &plugin_dir);
        }
        if std::env::var_os("GST_PLUGIN_PATH_1_0").is_none() {
            std::env::set_var("GST_PLUGIN_PATH_1_0", &plugin_dir);
        }
        if let Some(scanner) = scanner_path {
            if std::env::var_os("GST_PLUGIN_SCANNER_1_0").is_none() {
                std::env::set_var("GST_PLUGIN_SCANNER_1_0", &scanner);
            }
            if std::env::var_os("GST_PLUGIN_SCANNER").is_none() {
                std::env::set_var("GST_PLUGIN_SCANNER", &scanner);
            }
        }
        if let Some(gio_dir) = gio_modules_dir {
            if std::env::var_os("GIO_EXTRA_MODULES").is_none() {
                std::env::set_var("GIO_EXTRA_MODULES", &gio_dir);
            }
        }
        if let Some(reg) = registry_path {
            if std::env::var_os("GST_REGISTRY_1_0").is_none() {
                std::env::set_var("GST_REGISTRY_1_0", &reg);
            }
        }
    }
}

pub fn init_gstreamer() -> Result<(), String> {
    let mut err: Option<String> = None;
    GST_INIT.call_once(|| {
        configure_bundled_gstreamer_env();
        if let Err(e) = gst::init() {
            err = Some(format!("Failed to initialize GStreamer: {e}"));
        }
    });
    if let Some(msg) = err {
        Err(msg)
    } else {
        Ok(())
    }
}

/// Self-check used by `--verify-gstreamer` (including CI clean-PATH smoke tests)
/// to prove GStreamer libraries and core media playback plugins load properly.
pub fn verify_gstreamer_runtime() -> Result<String, String> {
    init_gstreamer()?;

    let mut missing: Vec<&str> = Vec::new();
    let mut verified: Vec<&str> = Vec::new();

    let required_any_groups: &[(&str, &[&str])] = &[
        ("playbin3/playbin", &["playbin3", "playbin"]),
        ("videoconvert", &["videoconvert"]),
        ("appsink", &["appsink"]),
        ("audioconvert", &["audioconvert"]),
        ("audioresample", &["audioresample"]),
        ("typefind", &["typefind"]),
        ("filesrc", &["filesrc"]),
        ("mp4 demuxer", &["qtdemux"]),
        (
            "audio sink",
            &[
                "wasapi2sink",
                "wasapisink",
                "directsoundsink",
                "osxaudiosink",
                "pulsesink",
                "pipewiresink",
                "alsasink",
                "autoaudiosink",
            ],
        ),
    ];

    for (label, candidates) in required_any_groups {
        let mut matched: Option<&str> = None;
        for name in *candidates {
            if gst::ElementFactory::make(name).build().is_ok() {
                matched = Some(*name);
                break;
            }
        }
        if let Some(name) = matched {
            verified.push(name);
        } else {
            missing.push(*label);
        }
    }

    if !missing.is_empty() {
        let plugin_sys = std::env::var("GST_PLUGIN_SYSTEM_PATH_1_0")
            .unwrap_or_else(|_| "<unset>".to_string());
        return Err(format!(
            "GStreamer ({}) is missing required playback elements: {} (GST_PLUGIN_SYSTEM_PATH_1_0={})",
            gst::version_string(),
            missing.join(", "),
            plugin_sys
        ));
    }

    Ok(format!(
        "GStreamer OK: {} [{}]",
        gst::version_string(),
        verified.join(", ")
    ))
}

#[derive(Clone)]
pub struct VideoFrameData {
    pub image: Arc<RenderImage>,
    pub bgra: Arc<Vec<u8>>,
    pub width: u32,
    pub height: u32,
    pub generation: u64,
}

struct SharedFrameSlot {
    latest: Mutex<Option<VideoFrameData>>,
    generation: AtomicU64,
    eos_reached: AtomicBool,
}

impl SharedFrameSlot {
    fn new() -> Self {
        Self {
            latest: Mutex::new(None),
            generation: AtomicU64::new(0),
            eos_reached: AtomicBool::new(false),
        }
    }
}

pub struct VideoPlayer {
    pipeline: Option<gst::Element>,
    slot: Arc<SharedFrameSlot>,
    current_path: Option<String>,
    playing: bool,
    muted: bool,
    rate: f64,
    natural_size: (u32, u32),
    duration_sec: f64,
    last_position_sec: f64,
}

impl Default for VideoPlayer {
    fn default() -> Self {
        Self::new()
    }
}

impl VideoPlayer {
    pub fn new() -> Self {
        Self {
            pipeline: None,
            slot: Arc::new(SharedFrameSlot::new()),
            current_path: None,
            playing: false,
            muted: false,
            rate: 1.0,
            natural_size: (0, 0),
            duration_sec: 0.0,
            last_position_sec: 0.0,
        }
    }

    pub fn close(&mut self) {
        if let Some(pipe) = self.pipeline.take() {
            let _ = pipe.set_state(gst::State::Null);
        }
        self.current_path = None;
        self.playing = false;
        self.natural_size = (0, 0);
        self.duration_sec = 0.0;
        self.last_position_sec = 0.0;
        *self.slot.latest.lock() = None;
        self.slot.eos_reached.store(false, Ordering::Relaxed);
    }

    pub fn open(&mut self, path: &str) -> Result<(), String> {
        init_gstreamer()?;
        self.close();

        let p = Path::new(path);
        if !p.is_file() {
            return Err(format!("Video file not found: {path}"));
        }
        let abs = p
            .canonicalize()
            .unwrap_or_else(|_| p.to_path_buf());
        let uri = file_path_to_uri(&abs);

        let playbin = gst::ElementFactory::make("playbin3")
            .build()
            .or_else(|_| gst::ElementFactory::make("playbin").build())
            .map_err(|e| format!("Failed to create GStreamer playbin: {e}"))?;

        let video_bin = gst::Bin::new();
        let convert = gst::ElementFactory::make("videoconvert")
            .build()
            .map_err(|e| format!("Missing videoconvert plugin: {e}"))?;
        let appsink_elem = gst::ElementFactory::make("appsink")
            .build()
            .map_err(|e| format!("Missing appsink plugin: {e}"))?;
        let appsink = appsink_elem
            .clone()
            .dynamic_cast::<gst_app::AppSink>()
            .map_err(|_| "Failed to cast appsink".to_string())?;

        let caps = gst_video::VideoCapsBuilder::new()
            .format(gst_video::VideoFormat::Bgra)
            .build();
        appsink.set_caps(Some(&caps));
        appsink.set_max_buffers(2);
        appsink.set_drop(true);
        appsink.set_sync(true);
        appsink.set_qos(true);
        appsink.set_property("max-lateness", 40_000_000i64);

        let slot_for_sample = Arc::clone(&self.slot);
        let slot_for_preroll = Arc::clone(&self.slot);
        appsink.set_callbacks(
            gst_app::AppSinkCallbacks::builder()
                .new_sample(move |sink| {
                    let sample = sink.pull_sample().map_err(|_| gst::FlowError::Eos)?;
                    let frame_gen = slot_for_sample.generation.fetch_add(1, Ordering::AcqRel) + 1;
                    if let Some(frame_data) = sample_to_render_image(&sample, frame_gen) {
                        *slot_for_sample.latest.lock() = Some(frame_data);
                    }
                    Ok(gst::FlowSuccess::Ok)
                })
                .new_preroll(move |sink| {
                    let sample = sink.pull_preroll().map_err(|_| gst::FlowError::Eos)?;
                    let frame_gen = slot_for_preroll.generation.fetch_add(1, Ordering::AcqRel) + 1;
                    if let Some(frame_data) = sample_to_render_image(&sample, frame_gen) {
                        *slot_for_preroll.latest.lock() = Some(frame_data);
                    }
                    Ok(gst::FlowSuccess::Ok)
                })
                .build(),
        );

        video_bin
            .add_many([&convert, &appsink_elem])
            .map_err(|e| format!("Failed to assemble video sink bin: {e}"))?;
        convert
            .link(&appsink_elem)
            .map_err(|e| format!("Failed to link videoconvert -> appsink: {e}"))?;
        let sink_pad = convert
            .static_pad("sink")
            .ok_or_else(|| "videoconvert missing sink pad".to_string())?;
        let ghost = gst::GhostPad::with_target(&sink_pad)
            .map_err(|e| format!("Failed to create ghost pad: {e}"))?;
        video_bin
            .add_pad(&ghost)
            .map_err(|e| format!("Failed to attach ghost pad: {e}"))?;

        playbin.set_property("uri", &uri);
        playbin.set_property("video-sink", &video_bin);
        playbin.set_property("mute", self.muted);

        if let Some(bus) = playbin.bus() {
            let slot_bus = Arc::clone(&self.slot);
            bus.set_sync_handler(move |_, msg| {
                if let gst::MessageView::Eos(_) = msg.view() {
                    slot_bus.eos_reached.store(true, Ordering::Release);
                }
                gst::BusSyncReply::Drop
            });
        }

        playbin
            .set_state(gst::State::Paused)
            .map_err(|e| format!("Failed to preroll video: {e}"))?;
        // Wait briefly for preroll so duration & first frame are ready quickly
        let _ = playbin.state(gst::ClockTime::from_mseconds(400));

        if let Some(dur) = playbin.query_duration::<gst::ClockTime>() {
            self.duration_sec = dur.nseconds() as f64 / 1_000_000_000.0;
        }

        self.current_path = Some(path.to_string());
        self.pipeline = Some(playbin);
        self.playing = false;
        self.last_position_sec = 0.0;
        Ok(())
    }

    #[allow(dead_code)]
    pub fn current_path(&self) -> Option<&str> {
        self.current_path.as_deref()
    }

    pub fn is_playing(&self) -> bool {
        self.playing
    }

    pub fn play(&mut self) {
        if self.pipeline.is_none() {
            return;
        }
        if self.slot.eos_reached.swap(false, Ordering::AcqRel) {
            self.seek(0.0);
        }
        let started = self
            .pipeline
            .as_ref()
            .is_some_and(|pipe| pipe.set_state(gst::State::Playing).is_ok());
        if started {
            self.playing = true;
            if (self.rate - 1.0).abs() > 0.01 {
                let pos = self.position();
                let _ = self.apply_seek_with_rate(pos, self.rate);
            }
        }
    }

    pub fn pause(&mut self) {
        if let Some(pipe) = &self.pipeline {
            let _ = pipe.set_state(gst::State::Paused);
            self.playing = false;
        }
    }

    pub fn toggle_play(&mut self) -> bool {
        if self.playing {
            self.pause();
        } else {
            self.play();
        }
        self.playing
    }

    pub fn seek(&mut self, seconds: f64) {
        let clamped = if self.duration_sec > 0.0 {
            seconds.clamp(0.0, self.duration_sec)
        } else {
            seconds.max(0.0)
        };
        self.slot.eos_reached.store(false, Ordering::Relaxed);
        if self.apply_seek_with_rate(clamped, self.rate) {
            self.last_position_sec = clamped;
        }
    }

    /// Seek and wait briefly for preroll so synchronized external audio starts in lockstep.
    pub fn seek_and_preroll(&mut self, seconds: f64) {
        self.pause();
        self.seek(seconds);
        if let Some(pipe) = &self.pipeline {
            let _ = pipe.state(gst::ClockTime::from_mseconds(250));
        }
    }

    fn apply_seek_with_rate(&self, seconds: f64, rate: f64) -> bool {
        let Some(pipe) = &self.pipeline else {
            return false;
        };
        let pos = gst::ClockTime::from_nseconds((seconds.max(0.0) * 1_000_000_000.0) as u64);
        pipe.seek(
            rate,
            gst::SeekFlags::FLUSH | gst::SeekFlags::ACCURATE,
            gst::SeekType::Set,
            pos,
            gst::SeekType::None,
            gst::ClockTime::NONE,
        )
        .is_ok()
    }

    pub fn set_rate(&mut self, rate: f64) {
        self.rate = rate.clamp(0.25, 4.0);
        if self.pipeline.is_some() {
            let pos = self.position();
            let _ = self.apply_seek_with_rate(pos, self.rate);
        }
    }

    pub fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
        if let Some(pipe) = &self.pipeline {
            pipe.set_property("mute", muted);
        }
    }

    pub fn poll_state(&mut self) -> (f64, f64, Option<VideoFrameData>) {
        if let Some(pipe) = &self.pipeline {
            if self.slot.eos_reached.load(Ordering::Acquire) && self.playing {
                let _ = pipe.set_state(gst::State::Paused);
                self.playing = false;
            }
            if let Some(pos) = pipe.query_position::<gst::ClockTime>() {
                self.last_position_sec = pos.nseconds() as f64 / 1_000_000_000.0;
            }
            if self.duration_sec <= 0.0 {
                if let Some(dur) = pipe.query_duration::<gst::ClockTime>() {
                    self.duration_sec = dur.nseconds() as f64 / 1_000_000_000.0;
                }
            }
        }
        let next_frame = self.slot.latest.lock().take();
        if let Some(f) = &next_frame {
            self.natural_size = (f.width, f.height);
        }
        (self.last_position_sec, self.duration_sec, next_frame)
    }

    pub fn position(&self) -> f64 {
        if let Some(pipe) = &self.pipeline {
            if let Some(pos) = pipe.query_position::<gst::ClockTime>() {
                return pos.nseconds() as f64 / 1_000_000_000.0;
            }
        }
        self.last_position_sec
    }

    pub fn duration(&self) -> f64 {
        self.duration_sec
    }

    #[allow(dead_code)]
    pub fn natural_size(&self) -> (u32, u32) {
        self.natural_size
    }

    #[allow(dead_code)]
    pub fn frame_generation(&self) -> u64 {
        self.slot.generation.load(Ordering::Acquire)
    }
}

impl Drop for VideoPlayer {
    fn drop(&mut self) {
        self.close();
    }
}

fn sample_to_render_image(sample: &gst::Sample, generation: u64) -> Option<VideoFrameData> {
    let caps = sample.caps()?;
    let info = gst_video::VideoInfo::from_caps(caps).ok()?;
    let width = info.width();
    let height = info.height();
    if width == 0 || height == 0 {
        return None;
    }

    let buffer = sample.buffer()?;
    let map = buffer.map_readable().ok()?;
    let stride = info.stride()[0] as usize;
    let row_bytes = (width as usize) * 4;
    let src = map.as_slice();

    let pixels = if stride == row_bytes && src.len() >= row_bytes * (height as usize) {
        src[..row_bytes * (height as usize)].to_vec()
    } else {
        let mut out = Vec::with_capacity(row_bytes * (height as usize));
        for y in 0..(height as usize) {
            let start = y * stride;
            let end = start + row_bytes;
            if end > src.len() {
                return None;
            }
            out.extend_from_slice(&src[start..end]);
        }
        out
    };

    let bgra = Arc::new(pixels.clone());
    // GPUI RenderImage interprets image::Frame pixels directly as BGRA.
    let img = RgbaImage::from_raw(width, height, pixels)?;
    let render_image = RenderImage::new(smallvec![Frame::new(img)]);
    Some(VideoFrameData {
        image: Arc::new(render_image),
        bgra,
        width,
        height,
        generation,
    })
}

fn encode_file_uri_from_str(raw: &str, is_windows: bool) -> String {
    let (prefix, cleaned) = if is_windows {
        if let Some(unc) = raw.strip_prefix(r"\\?\UNC\") {
            ("file://", unc)
        } else if let Some(stripped) = raw.strip_prefix(r"\\?\") {
            ("file:///", stripped)
        } else if let Some(unc) = raw.strip_prefix(r"\\") {
            ("file://", unc)
        } else {
            ("file:///", raw)
        }
    } else {
        ("file://", raw)
    };

    let mut encoded = String::with_capacity(cleaned.len() + prefix.len() + 8);
    encoded.push_str(prefix);

    for b in cleaned.as_bytes() {
        match *b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' | b':' => {
                encoded.push(*b as char);
            }
            b'\\' if is_windows => encoded.push('/'),
            other => {
                encoded.push_str(&format!("%{other:02X}"));
            }
        }
    }
    encoded
}

pub fn file_path_to_uri(path: &Path) -> String {
    let raw = path.to_string_lossy();
    encode_file_uri_from_str(&raw, cfg!(target_os = "windows"))
}

#[cfg(test)]
mod tests {
    use super::encode_file_uri_from_str;

    #[test]
    fn encodes_windows_verbatim_and_drive_paths_cleanly() {
        assert_eq!(
            encode_file_uri_from_str(r"\\?\C:\Users\Demo\My Video.mp4", true),
            "file:///C:/Users/Demo/My%20Video.mp4"
        );
        assert_eq!(
            encode_file_uri_from_str(r"D:\Clips\EP 01.mp4", true),
            "file:///D:/Clips/EP%2001.mp4"
        );
        assert_eq!(
            encode_file_uri_from_str(r"\\?\UNC\server\share\clip.mp4", true),
            "file://server/share/clip.mp4"
        );
    }

    #[test]
    fn encodes_unix_paths_cleanly() {
        assert_eq!(
            encode_file_uri_from_str("/tmp/my clip.mp4", false),
            "file:///tmp/my%20clip.mp4"
        );
    }
}
