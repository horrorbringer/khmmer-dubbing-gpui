use serde::{de::DeserializeOwned, Serialize};
use std::path::PathBuf;

use crate::models::{
    AsrCloudConfigs, BatchItemStatus, BatchQueueState, GlossaryEntry, LlmConfig, StudioSession,
    StudioToolDefaults, SubtitlePreset, ThemeMode, VoiceCastProfile,
};

#[derive(Debug, Clone)]
pub struct StudioStorage {
    base_dir: PathBuf,
}

impl Default for StudioStorage {
    fn default() -> Self {
        let base_dir = dirs::config_dir()
            .unwrap_or_else(std::env::temp_dir)
            .join("khmer-dub-studio");
        Self { base_dir }
    }
}

impl StudioStorage {
    #[allow(dead_code)]
    pub fn with_dir(base_dir: PathBuf) -> Self {
        Self { base_dir }
    }

    fn load_json<T: DeserializeOwned + Default>(&self, filename: &str) -> T {
        let path = self.base_dir.join(filename);
        std::fs::read_to_string(path)
            .ok()
            .and_then(|raw| serde_json::from_str::<T>(&raw).ok())
            .unwrap_or_default()
    }

    fn save_json<T: Serialize>(&self, filename: &str, value: &T) {
        let _ = std::fs::create_dir_all(&self.base_dir);
        let path = self.base_dir.join(filename);
        if let Ok(raw) = serde_json::to_string_pretty(value) {
            let _ = std::fs::write(path, format!("{raw}\n"));
        }
    }

    pub fn load_theme(&self) -> ThemeMode {
        self.load_json("theme.json")
    }

    pub fn save_theme(&self, theme: ThemeMode) {
        self.save_json("theme.json", &theme);
    }

    pub fn load_defaults(&self) -> StudioToolDefaults {
        self.load_json("studio_defaults.json")
    }

    pub fn save_defaults(&self, defaults: &StudioToolDefaults) {
        self.save_json("studio_defaults.json", defaults);
    }

    pub fn load_recent_sessions(&self) -> Vec<StudioSession> {
        self.load_json("recent_projects.json")
    }

    pub fn save_recent_sessions(&self, sessions: &[StudioSession]) {
        self.save_json("recent_projects.json", &sessions);
    }

    pub fn load_glossary(&self) -> Vec<GlossaryEntry> {
        self.load_json("glossary.json")
    }

    pub fn save_glossary(&self, entries: &[GlossaryEntry]) {
        self.save_json("glossary.json", &entries);
    }

    pub fn load_llm_config(&self) -> LlmConfig {
        self.load_json("llm_config.json")
    }

    pub fn save_llm_config(&self, cfg: &LlmConfig) {
        self.save_json("llm_config.json", cfg);
    }

    pub fn load_asr_cloud_configs(&self) -> AsrCloudConfigs {
        self.load_json("asr_config.json")
    }

    pub fn save_asr_cloud_configs(&self, cfg: &AsrCloudConfigs) {
        self.save_json("asr_config.json", cfg);
    }

    pub fn load_voice_profiles(&self) -> Vec<VoiceCastProfile> {
        self.load_json("voice_profiles.json")
    }

    pub fn save_voice_profiles(&self, profiles: &[VoiceCastProfile]) {
        let capped: Vec<_> = profiles.iter().take(30).cloned().collect();
        self.save_json("voice_profiles.json", &capped);
    }

    pub fn load_subtitle_presets(&self) -> Vec<SubtitlePreset> {
        self.load_json("subtitle_presets.json")
    }

    pub fn save_subtitle_presets(&self, presets: &[SubtitlePreset]) {
        let capped: Vec<_> = presets.iter().take(24).cloned().collect();
        self.save_json("subtitle_presets.json", &capped);
    }

    pub fn load_skipped_update(&self) -> String {
        self.load_json("skipped_update.json")
    }

    pub fn save_skipped_update(&self, version: &str) {
        self.save_json("skipped_update.json", &version);
    }

    pub fn load_batch_queue(&self) -> BatchQueueState {
        let mut state: BatchQueueState = self.load_json("batch_queue.json");
        if !matches!(state.mode.as_str(), "full" | "prepare" | "render") {
            state.mode = "full".to_string();
        }
        // Crash recovery: any episode stuck in Running from a closed session becomes Pending
        for item in &mut state.items {
            if item.status == BatchItemStatus::Running {
                item.status = BatchItemStatus::Pending;
            }
        }
        state
    }

    pub fn save_batch_queue(&self, state: &BatchQueueState) {
        self.save_json("batch_queue.json", state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persists_and_reloads_defaults_and_glossary() {
        let tmp = std::env::temp_dir().join(format!(
            "khmer_dub_studio_test_{}",
            std::process::id()
        ));
        let storage = StudioStorage::with_dir(tmp.clone());

        let mut defaults = StudioToolDefaults::default();
        defaults.asr_model = "small".into();
        defaults.burn_subtitles = true;
        storage.save_defaults(&defaults);
        assert_eq!(storage.load_defaults(), defaults);

        let glossary = vec![GlossaryEntry {
            id: "1".into(),
            source: "Xiao Ming".into(),
            target: "សៀវមីង".into(),
        }];
        storage.save_glossary(&glossary);
        assert_eq!(storage.load_glossary(), glossary);

        let mut bq = BatchQueueState::default();
        bq.mode = "render".into();
        bq.include_subfolders = true;
        bq.items.push(crate::models::BatchQueueItem {
            id: "ep-1".into(),
            video_path: "/tmp/EP01.mp4".into(),
            output_path: "/tmp/EP01_dubbed_km.mp4".into(),
            name: "EP01.mp4".into(),
            relative_dir: Some("Season 1".into()),
            size_bytes: Some(1024),
            status: BatchItemStatus::Running,
            enabled: true,
            error: None,
            translated_json: None,
            subtitles_path: None,
            sidecar_subtitle: None,
            elapsed_secs: None,
            current_step: 2,
            stage_label: None,
            stage_detail: None,
            sub_fraction: None,
        });
        storage.save_batch_queue(&bq);
        let reloaded = storage.load_batch_queue();
        assert_eq!(reloaded.mode, "render");
        assert!(reloaded.include_subfolders);
        assert_eq!(reloaded.items.len(), 1);
        // Running item recovers to Pending across restarts
        assert_eq!(reloaded.items[0].status, BatchItemStatus::Pending);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
