use std::sync::atomic::Ordering;

use gpui_kit::assets::IconName;
use gpui_kit::component::input::{Input, InputState};
use gpui_kit::component::Sizable as _;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use crate::backend;
use crate::models::*;
use crate::theme::{neutral_overlay, StudioPalette, StudioTokens, MONO_FONT_FAMILY};
use crate::ui::widgets::{
    menu_row, menu_row_icon, studio_bar, studio_btn, studio_btn_icon, studio_card, studio_icon_btn,
    studio_icon_btn_svg, studio_segment_item, studio_spinner, studio_svg, studio_tag,
    studio_toggle, with_tooltip, PillVariant,
};
use crate::ui::{ActiveMenu, LlmHealthState, SettingsTab, StudioApp};

impl StudioApp {
    /// Floating popup menu overlay for all dropdown selectors & action menus.
    pub fn render_active_menu_overlay(
        &self,
        p: &StudioPalette,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        let menu = self.active_menu.clone()?;
        let speakers = self.speakers();

        let card: Div = match menu {
            ActiveMenu::Project => self.render_project_menu_card(p, cx),
            ActiveMenu::Tools => self.render_tools_dropdown_card(p, cx),
            ActiveMenu::SourceLang => {
                let mut c = popup_card(215.0, p);
                for (id, lbl) in SOURCE_LANGUAGES {
                    let active = self.source_lang == *id;
                    let id_owned = (*id).to_string();
                    c = c.child(
                        menu_row_icon(
                            SharedString::from(format!("sl-{id}")),
                            None,
                            *lbl,
                            active,
                            false,
                            false,
                            p,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.source_lang = id_owned.clone();
                            this.close_menu();
                            cx.notify();
                        })),
                    );
                }
                c
            }
            ActiveMenu::AsrBackend => {
                let mut c = popup_card(254.0, p).child(menu_header("SPEECH RECOGNITION", p));
                for b in AsrBackend::ALL {
                    let active = self.asr_backend == b;
                    c = c.child(
                        menu_row_icon(
                            SharedString::from(format!("ab-{}", b.as_str())),
                            None,
                            b.label(),
                            active,
                            false,
                            false,
                            p,
                        )
                        .on_click(cx.listener(move |this, _, window, cx| {
                            this.asr_backend = b;
                            this.sync_cloud_asr_inputs(window, cx);
                            if b != AsrBackend::Local {
                                this.close_menu();
                            }
                            cx.notify();
                        })),
                    );
                }
                if self.asr_backend == AsrBackend::Local {
                    c = c
                        .child(div().h(px(1.0)).my(px(4.0)).bg(p.border))
                        .child(menu_header("LOCAL WHISPER MODEL", p));
                    for m in ASR_LOCAL_MODELS {
                        let active = self.asr_model == m.value;
                        let val = m.value.to_string();
                        c = c.child(
                            menu_row_icon(
                                SharedString::from(format!("am-{}", m.value)),
                                None,
                                m.label,
                                active,
                                false,
                                false,
                                p,
                            )
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.asr_model = val.clone();
                                this.close_menu();
                                cx.notify();
                            })),
                        );
                    }
                }
                c
            }
            ActiveMenu::AsrModel => {
                let mut c = popup_card(244.0, p);
                for m in ASR_LOCAL_MODELS {
                    let active = self.asr_model == m.value;
                    let val = m.value.to_string();
                    c = c.child(
                        menu_row_icon(
                            SharedString::from(format!("am-{}", m.value)),
                            None,
                            m.label,
                            active,
                            false,
                            false,
                            p,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.asr_model = val.clone();
                            this.close_menu();
                            cx.notify();
                        })),
                    );
                }
                c
            }
            ActiveMenu::TranslateBackend => {
                let mut c = popup_card(236.0, p);
                for (id, lbl) in TRANSLATE_BACKENDS {
                    let active = self.translate_backend == *id;
                    let id_s = (*id).to_string();
                    c = c.child(
                        menu_row_icon(
                            SharedString::from(format!("trb-{id}")),
                            None,
                            *lbl,
                            active,
                            false,
                            false,
                            p,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.translate_backend = id_s.clone();
                            this.close_menu();
                            cx.notify();
                        })),
                    );
                }
                c
            }
            ActiveMenu::TtsBackend => {
                let mut c = popup_card(244.0, p);
                for (id, lbl) in TTS_BACKENDS {
                    let active = self.tts_backend == *id;
                    let id_s = (*id).to_string();
                    c = c.child(
                        menu_row_icon(
                            SharedString::from(format!("ttsb-{id}")),
                            None,
                            *lbl,
                            active,
                            false,
                            false,
                            p,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.switch_tts_backend(id_s.clone());
                            this.close_menu();
                            cx.notify();
                        })),
                    );
                }
                c
            }
            ActiveMenu::MixPresets => {
                popup_card(280.0, p)
                    .child(menu_header("QUICK MIX PRESETS", p))
                    .child(
                        menu_row(
                            "mp-clean",
                            "Clean Khmer Voice (0% Original)",
                            self.running,
                            false,
                            p,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.bg_volume = 0.0;
                            this.duck = false;
                            this.remove_vocals = false;
                            this.active_menu = None;
                            cx.notify();
                        })),
                    )
                    .child(
                        menu_row(
                            "mp-music",
                            "Music Bed (25% · Mute Speech · Duck)",
                            self.running,
                            false,
                            p,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.bg_volume = 0.25;
                            this.remove_vocals = true;
                            this.duck = true;
                            this.active_menu = None;
                            cx.notify();
                        })),
                    )
                    .child(
                        menu_row(
                            "mp-bal",
                            "Balanced Original (15% · Auto-Duck)",
                            self.running,
                            false,
                            p,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.bg_volume = 0.15;
                            this.remove_vocals = false;
                            this.duck = true;
                            this.active_menu = None;
                            cx.notify();
                        })),
                    )
            }
            ActiveMenu::SubFormat => {
                let mut c = popup_card(194.0, p);
                for (val, lbl) in [
                    ("none", "None"),
                    ("srt", "Export .SRT"),
                    ("vtt", "Export .VTT"),
                    ("ass", "Export .ASS (Styled)"),
                ] {
                    let active = self.subtitle_format == val;
                    let v_s = val.to_string();
                    c = c.child(
                        menu_row_icon(
                            SharedString::from(format!("sf-{val}")),
                            None,
                            lbl,
                            active,
                            false,
                            false,
                            p,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.subtitle_format = v_s.clone();
                            this.close_menu();
                            cx.notify();
                        })),
                    );
                }
                c
            }
            ActiveMenu::SubFont => {
                let mut c = popup_card(196.0, p);
                for &font in SUBTITLE_FONTS {
                    let active = self.subtitle_config.font_name == font;
                    let f_s = font.to_string();
                    c = c.child(
                        menu_row_icon(
                            SharedString::from(format!("sfont-{font}")),
                            None,
                            font,
                            active,
                            false,
                            false,
                            p,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.subtitle_config.font_name = f_s.clone();
                            this.close_menu();
                            cx.notify();
                        })),
                    );
                }
                c
            }
            ActiveMenu::SubAnimation => {
                let mut c = popup_card(172.0, p);
                for anim in SubtitleAnimation::ALL {
                    let active = self.subtitle_config.animation == anim;
                    c = c.child(
                        menu_row_icon(
                            SharedString::from(format!("sanim-{}", anim.as_str())),
                            None,
                            anim.label(),
                            active,
                            false,
                            false,
                            p,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.subtitle_config.animation = anim;
                            this.close_menu();
                            cx.notify();
                        })),
                    );
                }
                c
            }
            ActiveMenu::SubFontSize => {
                let mut c = popup_card(160.0, p);
                for sz in [16u32, 20, 24, 28, 34] {
                    let active = self.subtitle_font_size == sz;
                    c = c.child(
                        menu_row_icon(
                            SharedString::from(format!("sfs-{sz}")),
                            None,
                            format!("{sz} px"),
                            active,
                            false,
                            false,
                            p,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.subtitle_font_size = sz;
                            this.close_menu();
                            cx.notify();
                        })),
                    );
                }
                c
            }
            ActiveMenu::SubMargin => {
                let mut c = popup_card(180.0, p);
                for (mg, lbl) in [(16u32, "Low (16 px)"), (28, "Standard (28 px)"), (52, "Mid (52 px)"), (84, "High (84 px)")] {
                    let active = self.subtitle_margin_v == mg;
                    c = c.child(
                        menu_row_icon(
                            SharedString::from(format!("smg-{mg}")),
                            None,
                            lbl,
                            active,
                            false,
                            false,
                            p,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.subtitle_margin_v = mg;
                            this.close_menu();
                            cx.notify();
                        })),
                    );
                }
                c
            }
            ActiveMenu::SpeakerVoice(spk) => {
                let current = self
                    .speaker_voices
                    .get(&spk)
                    .map(|s| s.as_str())
                    .unwrap_or(&self.tts_voice);
                let header = if self.tts_backend == "gemini" {
                    format!("GEMINI VOICE FOR {spk}")
                } else {
                    format!("VOICE FOR {spk}")
                };
                let mut c = popup_card(252.0, p).child(menu_header(&header, p));
                for v in voices_for_backend(&self.tts_backend) {
                    let active = current == v.id;
                    let vid = v.id.to_string();
                    let s_name = spk.clone();
                    c = c.child(
                        menu_row_icon(
                            SharedString::from(format!("sv-{}-{}", spk, v.id)),
                            None,
                            v.label,
                            active,
                            false,
                            false,
                            p,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.speaker_voices_edited = true;
                            this.speaker_voices.insert(s_name.clone(), vid.clone());
                            if s_name == "SPEAKER_00" || this.speakers().len() <= 1 {
                                this.tts_voice = vid.clone();
                            }
                            let affected: Vec<usize> = this
                                .segments
                                .iter()
                                .enumerate()
                                .filter_map(|(i, seg)| {
                                    let key = if seg.speaker.is_empty() {
                                        "SPEAKER_00"
                                    } else {
                                        seg.speaker.as_str()
                                    };
                                    (key == s_name).then_some(i)
                                })
                                .collect();
                            for i in affected {
                                this.preview_meta.remove(&i);
                            }
                            this.close_menu();
                            cx.notify();
                        })),
                    );
                }
                if self.speaker_voices_edited {
                    c = c
                        .child(div().h(px(1.0)).my(px(4.0)).bg(p.border))
                        .child(
                            menu_row_icon(
                                SharedString::from(format!("sv-reset-auto-{spk}")),
                                Some(IconName::RotateCcw),
                                "Reset to Auto Gender Detect",
                                false,
                                false,
                                false,
                                p,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.reset_auto_speaker_voices();
                                if !this.translated_json_path.trim().is_empty() {
                                    if let Ok(raw) =
                                        backend::load_translated_json(&this.translated_json_path)
                                    {
                                        let genders: Option<std::collections::HashMap<String, String>> = raw
                                            .get("speaker_genders")
                                            .and_then(|v| serde_json::from_value(v.clone()).ok());
                                        let pitches: Option<std::collections::HashMap<String, f64>> = raw
                                            .get("speaker_pitches")
                                            .and_then(|v| serde_json::from_value(v.clone()).ok());
                                        let auto_voices = resolve_speaker_voices_for_backend(
                                            genders.as_ref(),
                                            pitches.as_ref(),
                                            &this.tts_backend,
                                        );
                                        if !auto_voices.is_empty() {
                                            this.speaker_voices = auto_voices;
                                        }
                                    }
                                }
                                this.preview_meta.clear();
                                this.close_menu();
                                this.status_label =
                                    "Voice assignment reset to automatic gender detection"
                                        .to_string();
                                cx.notify();
                            })),
                        );
                }
                c
            }
            ActiveMenu::MergeSpeaker(src_spk) => {
                let mut c = popup_card(236.0, p)
                    .child(menu_header(&format!("MERGE {src_spk} INTO"), p));
                for dst in &speakers {
                    if dst == &src_spk {
                        continue;
                    }
                    let src_c = src_spk.clone();
                    let dst_c = dst.clone();
                    c = c.child(
                        menu_row_icon(
                            SharedString::from(format!("ms-{src_spk}-{dst}")),
                            Some(IconName::GitMerge),
                            dst.clone(),
                            false,
                            false,
                            false,
                            p,
                        )
                        .on_click(cx.listener(move |this, _, window, cx| {
                            let (next, moved) = merge_speaker_in_segments(&this.segments, &src_c, &dst_c);
                            if moved > 0 {
                                this.push_undo_snapshot();
                                this.segments = next;
                            }
                            this.custom_speakers.retain(|s| s != &src_c);
                            this.speaker_voices.remove(&src_c);
                            if this.speaker_filter.as_deref() == Some(src_c.as_str()) {
                                this.speaker_filter = Some(dst_c.clone());
                            }
                            this.mark_script_dirty();
                            this.close_menu();
                            let msg = format!("Merged {src_c} into {dst_c} ({moved} lines)");
                            this.status_label = msg.clone();
                            StudioApp::push_toast_success(window, msg, cx);
                            cx.notify();
                        })),
                    );
                }
                c
            }
            ActiveMenu::VoiceCast => {
                let mut c = popup_card(276.0, p)
                    .child(
                        menu_row_icon("vc-save", Some(IconName::Save), "Save Current Cast…", false, false, false, p).on_click(
                            cx.listener(|this, _, window, cx| {
                                this.close_menu();
                                this.save_profile_input
                                    .update(cx, |i, cx| i.set_value("", window, cx));
                                this.show_save_profile_modal = true;
                                cx.notify();
                            }),
                        ),
                    )
                    .child(div().h(px(1.0)).my(px(4.0)).bg(p.border))
                    .child(menu_header("BUILT-IN KHMER CASTS", p));

                for prof in builtin_voice_casts_for_backend(&self.tts_backend) {
                    let p_clone = prof.clone();
                    c = c.child(
                        menu_row_icon(
                            SharedString::from(format!("vc-bi-{}", prof.id)),
                            Some(IconName::Users),
                            prof.name.clone(),
                            false,
                            false,
                            false,
                            p,
                        )
                        .on_click(cx.listener(move |this, _, window, cx| {
                            this.speaker_voices_edited = true;
                            this.tts_voice = p_clone.default_voice.clone();
                            this.speaker_voices = p_clone.speaker_voices.clone();
                            for k in p_clone.speaker_voices.keys() {
                                if !this.custom_speakers.contains(k) {
                                    this.custom_speakers.push(k.clone());
                                }
                            }
                            this.mark_script_dirty();
                            this.close_menu();
                            let msg = format!("Applied cast \"{}\"", p_clone.name);
                            this.status_label = msg.clone();
                            StudioApp::push_toast_info(window, msg, cx);
                            cx.notify();
                        })),
                    );
                }
                if !self.voice_profiles.is_empty() {
                    c = c
                        .child(div().h(px(1.0)).my(px(4.0)).bg(p.border))
                        .child(menu_header("SAVED CASTS", p));
                    for prof in &self.voice_profiles {
                        let p_clone = prof.clone();
                        let del_id = prof.id.clone();
                        c = c.child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(4.0))
                                .child(
                                    menu_row_icon(
                                        SharedString::from(format!("vc-sv-{}", prof.id)),
                                        Some(IconName::Users),
                                        format!("{} ({} spk)", prof.name, prof.speaker_voices.len()),
                                        false,
                                        false,
                                        false,
                                        p,
                                    )
                                    .flex_1()
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        this.speaker_voices_edited = true;
                                        this.tts_voice = p_clone.default_voice.clone();
                                        this.speaker_voices = p_clone.speaker_voices.clone();
                                        this.close_menu();
                                        let msg = format!("Applied cast \"{}\"", p_clone.name);
                                        this.status_label = msg.clone();
                                        StudioApp::push_toast_info(window, msg, cx);
                                        cx.notify();
                                    })),
                                )
                                .child(
                                    with_tooltip(
                                        studio_icon_btn_svg(
                                            SharedString::from(format!("vc-del-{}", prof.id)),
                                            IconName::Trash,
                                            PillVariant::Subtle,
                                            false,
                                            p,
                                        )
                                        .h(px(22.0))
                                        .min_w(px(22.0))
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.voice_profiles.retain(|x| x.id != del_id);
                                            this.storage.save_voice_profiles(&this.voice_profiles);
                                            cx.notify();
                                        })),
                                        "Delete saved cast",
                                    ),
                                ),
                        );
                    }
                }
                c
            }
            ActiveMenu::RowSpeaker(idx) => {
                let current = self
                    .segments
                    .get(idx)
                    .map(|s| {
                        if s.speaker.is_empty() {
                            "SPEAKER_00"
                        } else {
                            s.speaker.as_str()
                        }
                    })
                    .unwrap_or("SPEAKER_00")
                    .to_string();
                let mut c = popup_card(248.0, p)
                    .child(menu_header(&format!("LINE #{} SPEAKER", idx + 1), p));
                for spk in &speakers {
                    let active = current == *spk;
                    let s_owned = spk.clone();
                    let pal = get_speaker_palette(spk, &speakers);
                    let voice_id = self
                        .speaker_voices
                        .get(spk)
                        .map(|s| s.as_str())
                        .unwrap_or(&self.tts_voice);
                    let label = if supports_voice_picker(&self.tts_backend) {
                        format!("{spk} · {}", voice_label(voice_id))
                    } else {
                        spk.clone()
                    };
                    c = c.child(
                        div()
                            .id(SharedString::from(format!("rs-{idx}-{spk}")))
                            .h(px(28.0))
                            .px(px(10.0))
                            .rounded(px(StudioTokens::RADIUS_SM))
                            .cursor_pointer()
                            .bg(if active { p.primary_bg } else { gpui_kit::transparent_black() })
                            .hover(|s| s.bg(p.bg_hover))
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(6.0))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if idx < this.segments.len() {
                                    this.push_undo_snapshot();
                                    this.segments[idx].speaker = s_owned.clone();
                                    this.preview_meta.remove(&idx);
                                    this.mark_script_dirty();
                                }
                                this.close_menu();
                                cx.notify();
                            }))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(7.0))
                                    .min_w_0()
                                    .child(
                                        div()
                                            .size(px(7.0))
                                            .rounded(px(999.0))
                                            .bg(rgb(pal.dot))
                                            .flex_shrink_0(),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .font_weight(if active {
                                                FontWeight::SEMIBOLD
                                            } else {
                                                FontWeight::NORMAL
                                            })
                                            .text_color(if active { p.primary } else { p.text_main })
                                            .overflow_hidden()
                                            .text_ellipsis()
                                            .whitespace_nowrap()
                                            .child(label),
                                    ),
                            )
                            .when(active, |d| {
                                d.child(studio_svg(IconName::Check, 12.0).text_color(p.primary))
                            }),
                    );
                }
                c = c.child(div().h(px(1.0)).my(px(3.0)).bg(p.border)).child(
                    menu_row_icon(
                        SharedString::from(format!("rs-add-{idx}")),
                        Some(IconName::Plus),
                        "Add New Speaker & Assign",
                        false,
                        false,
                        false,
                        p,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        let new_spk = this.add_speaker_returning_name(cx);
                        if idx < this.segments.len() {
                            this.push_undo_snapshot();
                            this.segments[idx].speaker = new_spk.clone();
                            this.preview_meta.remove(&idx);
                            this.mark_script_dirty();
                            this.status_label =
                                format!("Added {new_spk} and assigned to line #{}", idx + 1);
                        }
                        this.close_menu();
                        cx.notify();
                    })),
                );
                if supports_voice_picker(&self.tts_backend) {
                    let cur_for_voice = current.clone();
                    c = c.child(
                        menu_row_icon(
                            SharedString::from(format!("rs-voice-{idx}")),
                            Some(IconName::Volume2),
                            format!("Change Voice for {current}…"),
                            false,
                            false,
                            false,
                            p,
                        )
                        .on_click(cx.listener(move |this, ev: &ClickEvent, _, cx| {
                            this.toggle_menu_at(
                                ActiveMenu::SpeakerVoice(cur_for_voice.clone()),
                                ev.position(),
                                cx,
                            );
                        })),
                    );
                }
                c
            }
            ActiveMenu::RowActions(idx) => {
                let seg = self.segments.get(idx).cloned();
                let slot_dur = seg.as_ref().map(|s| s.end - s.start).unwrap_or(0.0);
                let has_km = seg.as_ref().is_some_and(|s| !s.km_text.trim().is_empty());
                let has_src = seg.as_ref().is_some_and(|s| !s.source_text.trim().is_empty());
                let start = seg.as_ref().map(|s| s.start).unwrap_or(0.0);
                let has_tuning = seg
                    .as_ref()
                    .is_some_and(|s| s.rate.unwrap_or(0) != 0 || s.pitch.unwrap_or(0) != 0);

                popup_card(240.0, p)
                    .child(menu_header(&format!("LINE #{} ACTIONS", idx + 1), p))
                    .child(
                        menu_row_icon("ra-prev", Some(IconName::Play), "Preview Khmer TTS", false, !has_km, false, p).on_click(
                            cx.listener(move |this, _, _, cx| {
                                this.close_menu();
                                this.preview_segment(idx, cx);
                            }),
                        ),
                    )
                    .child(
                        menu_row_icon(
                            "ra-retrans",
                            Some(IconName::RefreshCw),
                            format!("Re-translate Line ({})", self.translate_backend),
                            false,
                            !has_src || self.translated_json_path.is_empty(),
                            false,
                            p,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.close_menu();
                            this.retranslate(Some(vec![idx]), None, cx);
                        })),
                    )
                    .child(
                        menu_row_icon("ra-seek", Some(IconName::Crosshair), format!("Seek Playhead ({start:.1}s)"), false, false, false, p)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.close_menu();
                                this.seek_video(start, cx);
                            })),
                    )
                    .child(div().h(px(1.0)).my(px(4.0)).bg(p.border))
                    .child(
                        menu_row_icon("ra-add", Some(IconName::Plus), "Insert Line Below", false, false, false, p).on_click(
                            cx.listener(move |this, _, window, cx| {
                                this.close_menu();
                                this.add_segment_after(idx, window, cx);
                            }),
                        ),
                    )
                    .child(
                        menu_row_icon("ra-split", Some(IconName::Scissors), "Split Line", false, slot_dur < 0.4, false, p).on_click(
                            cx.listener(move |this, _, window, cx| {
                                this.close_menu();
                                this.split_segment(idx, window, cx);
                            }),
                        ),
                    )
                    .child(
                        menu_row_icon(
                            "ra-merge",
                            Some(IconName::ArrowRightLeft),
                            "Merge with Next",
                            false,
                            idx + 1 >= self.segments.len(),
                            false,
                            p,
                        )
                        .on_click(cx.listener(move |this, _, window, cx| {
                            this.close_menu();
                            this.merge_segment_with_next(idx, window, cx);
                        })),
                    )
                    .child(
                        menu_row_icon("ra-reset", Some(IconName::RotateCcw), "Reset Rate / Pitch", false, !has_tuning, false, p)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(s) = this.segments.get_mut(idx) {
                                    s.rate = Some(0);
                                    s.pitch = Some(0);
                                    this.preview_meta.remove(&idx);
                                    this.mark_script_dirty();
                                }
                                this.close_menu();
                                cx.notify();
                            })),
                    )
                    .child(div().h(px(1.0)).my(px(4.0)).bg(p.border))
                    .child(
                        menu_row_icon("ra-del", Some(IconName::Trash), "Delete Line", false, self.segments.len() <= 1, true, p)
                            .on_click(cx.listener(move |this, _, window, cx| {
                                this.close_menu();
                                this.remove_segment(idx, window, cx);
                            })),
                    )
            }
            ActiveMenu::EmbeddedSubTrack => {
                let mut c = popup_card(240.0, p);
                for s in self.embedded_subs.iter().filter(|s| s.is_text) {
                    let si = s.stream_index;
                    let lbl = format!(
                        "#{} {} ({}){}",
                        si,
                        if s.language.is_empty() { "und" } else { &s.language },
                        s.codec_name,
                        if s.title.is_empty() {
                            String::new()
                        } else {
                            format!(" - {}", s.title)
                        }
                    );
                    c = c.child(
                        menu_row(
                            SharedString::from(format!("emb-tr-{si}")),
                            lbl,
                            false,
                            false,
                            p,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.selected_sub_stream = si;
                            this.active_menu = None;
                            cx.notify();
                        })),
                    );
                }
                c
            }
            ActiveMenu::PlaybackRate => {
                let mut c = popup_card(120.0, p);
                for r in [0.75, 1.0, 1.25, 1.5] {
                    c = c.child(
                        menu_row(
                            SharedString::from(format!("pr-{r}")),
                            format!("{r}x"),
                            false,
                            false,
                            p,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.set_playback_rate(r, cx);
                            this.active_menu = None;
                        })),
                    );
                }
                c
            }
        };

        let menu_content = div()
            .id("active-menu-scroll")
            .max_h(px(560.0))
            .overflow_y_scroll()
            .rounded(px(9.0))
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(card);

        let overlay = if let Some(pos) = self.active_menu_anchor {
            div()
                .id("menu-backdrop")
                .absolute()
                .inset_0()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, _, _, cx| {
                        this.close_menu();
                        cx.notify();
                    }),
                )
                .child(
                    anchored()
                        .position(point(pos.x, pos.y + px(8.0)))
                        .snap_to_window_with_margin(px(8.0))
                        .child(menu_content),
                )
        } else {
            div()
                .id("menu-backdrop")
                .absolute()
                .inset_0()
                .bg(neutral_overlay(0.18))
                .flex()
                .items_center()
                .justify_center()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, _, _, cx| {
                        this.close_menu();
                        cx.notify();
                    }),
                )
                .child(menu_content)
        };

        Some(overlay.into_any_element())
    }

    fn render_tools_dropdown_card(&self, p: &StudioPalette, cx: &mut Context<Self>) -> Div {
        let warn_cnt = self.warning_indices().len();
        let fast_indices = get_fast_line_indices(&self.segments, &self.preview_meta);
        let fast_cnt = fast_indices.len();
        let has_segs = !self.segments.is_empty();
        let has_video = !self.video_path.trim().is_empty();
        let has_media = !self.finished_video.is_empty() || has_video;

        popup_card(292.0, p)
            .child(
                menu_row_icon(
                    "tm-glossary",
                    Some(IconName::Languages),
                    format!("Glossary ({})", self.glossary_map().len()),
                    false,
                    self.running || self.retranslating,
                    false,
                    p,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.close_menu();
                    this.show_glossary_modal = true;
                    cx.notify();
                })),
            )
            .when(has_video && has_segs, |c| {
                c.child(
                    menu_row_icon(
                        "tm-retranscribe",
                        Some(IconName::RefreshCw),
                        "Re-transcribe Video (M1)",
                        false,
                        self.running || self.retranslating,
                        false,
                        p,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.close_menu();
                        this.run_pipeline_fresh("transcribe", cx);
                    })),
                )
            })
            .child(
                menu_row_icon(
                    "tm-autofit",
                    Some(IconName::ArrowRightLeft),
                    format!("Auto-Fit Tight Gaps ({warn_cnt})"),
                    false,
                    self.running || self.retranslating || warn_cnt == 0,
                    false,
                    p,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.close_menu();
                    this.auto_fit_warnings(cx);
                })),
            )
            .child(
                menu_row_icon(
                    "tm-shorten",
                    Some(IconName::Scissors),
                    format!("Shorten Fast Lines ({fast_cnt})"),
                    false,
                    self.running
                        || self.retranslating
                        || fast_cnt == 0
                        || self.translated_json_path.is_empty(),
                    false,
                    p,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.close_menu();
                    this.retranslate(Some(fast_indices.clone()), Some(LlmTone::Concise), cx);
                })),
            )
            .child(
                menu_row_icon(
                    "tm-manual-trans",
                    Some(IconName::ExternalLink),
                    "Manual Translate (Browser)…",
                    false,
                    self.running || self.retranslating || !has_segs,
                    false,
                    p,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.close_menu();
                    this.manual_translate_batch_idx = 0;
                    this.show_manual_translate_modal = true;
                    cx.notify();
                })),
            )
            .child(
                menu_row_icon(
                    "tm-retrans-all",
                    Some(IconName::Sparkles),
                    format!("Re-translate All ({})", self.translate_backend),
                    false,
                    self.running
                        || self.retranslating
                        || !has_segs
                        || self.translated_json_path.is_empty(),
                    false,
                    p,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.close_menu();
                    this.retranslate(None, None, cx);
                })),
            )
            .child(div().h(px(1.0)).my(px(4.0)).bg(p.border))
            .child(
                menu_row_icon("tm-add-line", Some(IconName::Plus), "Add Line Below", false, self.running, false, p).on_click(
                    cx.listener(|this, _, window, cx| {
                        this.close_menu();
                        let target = this
                            .active_index
                            .unwrap_or_else(|| this.segments.len().saturating_sub(1));
                        this.add_segment_after(target, window, cx);
                    }),
                ),
            )
            .child(
                menu_row_icon(
                    "tm-split-line",
                    Some(IconName::Scissors),
                    "Split Selected Line",
                    false,
                    self.running || self.active_index.is_none(),
                    false,
                    p,
                )
                .on_click(cx.listener(|this, _, window, cx| {
                    this.close_menu();
                    if let Some(idx) = this.active_index {
                        this.split_segment(idx, window, cx);
                    }
                })),
            )
            .child(
                menu_row_icon(
                    "tm-merge-next",
                    Some(IconName::ArrowRightLeft),
                    "Merge with Next Line",
                    false,
                    self.running
                        || self
                            .active_index
                            .map(|i| i + 1 >= self.segments.len())
                            .unwrap_or(true),
                    false,
                    p,
                )
                .on_click(cx.listener(|this, _, window, cx| {
                    this.close_menu();
                    if let Some(idx) = this.active_index {
                        this.merge_segment_with_next(idx, window, cx);
                    }
                })),
            )
            .child(div().h(px(1.0)).my(px(4.0)).bg(p.border))
            .child(menu_header("EXPORTS", p))
            .child(
                menu_row_icon(
                    "tm-exp-srt",
                    Some(IconName::Captions),
                    "Export .SRT Subtitles",
                    false,
                    self.running || !has_segs,
                    false,
                    p,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.close_menu();
                    this.export_subtitles_now("srt", cx);
                })),
            )
            .child(
                menu_row_icon(
                    "tm-exp-vtt",
                    Some(IconName::Captions),
                    "Export .VTT Subtitles",
                    false,
                    self.running || !has_segs,
                    false,
                    p,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.close_menu();
                    this.export_subtitles_now("vtt", cx);
                })),
            )
            .child(
                menu_row_icon(
                    "tm-exp-ass",
                    Some(IconName::Sparkles),
                    "Export .ASS Subtitles (Styled)",
                    false,
                    self.running || !has_segs,
                    false,
                    p,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.close_menu();
                    this.export_subtitles_now("ass", cx);
                })),
            )
            .child(
                menu_row_icon(
                    "tm-quick-burn",
                    Some(IconName::Film),
                    if self.burning_subtitles_only {
                        "Burning Subtitles…"
                    } else {
                        "Quick Burn Subtitles onto Video"
                    },
                    false,
                    self.running || self.burning_subtitles_only || !has_segs || !has_media,
                    false,
                    p,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.close_menu();
                    this.quick_burn_subtitles_now(cx);
                })),
            )
            .child(
                menu_row_icon("tm-exp-mp3", Some(IconName::Download), "Export Audio (.MP3)", false, self.running || !has_media, false, p)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.close_menu();
                        this.export_audio_now("mp3", cx);
                    })),
            )
            .child(
                menu_row_icon("tm-exp-wav", Some(IconName::Download), "Export Audio (.WAV 48 kHz)", false, self.running || !has_media, false, p)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.close_menu();
                        this.export_audio_now("wav", cx);
                    })),
            )
            .child(
                menu_row_icon(
                    "tm-exp-short",
                    Some(IconName::Film),
                    "Export 9:16 Short (TikTok/Reels)",
                    false,
                    self.running || !has_media,
                    false,
                    p,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.close_menu();
                    this.export_vertical_short_now(cx);
                })),
            )
    }

    /// Renders all open drawers, modals, and popovers above the studio shell.
    pub fn render_overlays(
        &self,
        p: &StudioPalette,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Vec<AnyElement> {
        let mut layers = Vec::new();

        if let Some(idx) = self.tuning_row_idx {
            if let Some(el) = self.render_line_tuning_modal(idx, p, cx) {
                layers.push(el);
            }
        }
        if self.show_logs_drawer {
            layers.push(self.render_logs_drawer(p, cx));
        }
        if self.show_batch_drawer {
            layers.push(self.render_batch_drawer(p, cx));
        }
        if self.show_glossary_modal {
            layers.push(self.render_glossary_modal(p, cx));
        }
        if self.show_manual_translate_modal {
            layers.push(self.render_manual_translate_modal(p, cx));
        }
        if self.show_settings_modal {
            layers.push(self.render_settings_modal(p, window, cx));
        }
        if self.show_setup_wizard {
            layers.push(self.render_setup_wizard(p, cx));
        }
        if self.show_save_profile_modal {
            layers.push(self.render_save_profile_modal(p, cx));
        }
        if self.show_update_modal {
            if let Some(el) = self.render_update_modal(p, cx) {
                layers.push(el);
            }
        }

        layers
    }

    fn render_line_tuning_modal(
        &self,
        idx: usize,
        p: &StudioPalette,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        let seg = self.segments.get(idx)?;
        let rate = seg.rate.unwrap_or(0);
        let pitch = seg.pitch.unwrap_or(0);
        let cur_voice = seg
            .voice
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("");
        let cur_emotion = seg
            .emotion
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("");
        let has_override = !cur_voice.is_empty()
            || seg.rate.is_some()
            || seg.pitch.is_some()
            || !cur_emotion.is_empty();

        let spk_key = if seg.speaker.is_empty() {
            "SPEAKER_00"
        } else {
            seg.speaker.as_str()
        };
        let spk_default_voice = self
            .speaker_voices
            .get(spk_key)
            .map(|s| s.as_str())
            .unwrap_or(&self.tts_voice);
        let mut voice_pills = div().flex().items_center().flex_wrap().gap(px(5.0)).child(
            studio_btn(
                "tune-voice-auto",
                format!("Auto ({})", voice_label(spk_default_voice)),
                if cur_voice.is_empty() {
                    PillVariant::PrimaryGhost
                } else {
                    PillVariant::Default
                },
                false,
                p,
            )
            .on_click(cx.listener(move |this, _, _, cx| {
                if let Some(s) = this.segments.get_mut(idx) {
                    s.voice = None;
                    this.preview_meta.remove(&idx);
                    this.mark_script_dirty();
                    cx.notify();
                }
            })),
        );
        for v in voices_for_backend(&self.tts_backend) {
            let active = cur_voice.eq_ignore_ascii_case(v.id);
            let vid = v.id.to_string();
            voice_pills = voice_pills.child(
                studio_btn(
                    SharedString::from(format!("tune-voice-{}", v.id)),
                    v.label,
                    if active {
                        PillVariant::PrimaryGhost
                    } else {
                        PillVariant::Default
                    },
                    false,
                    p,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    if let Some(s) = this.segments.get_mut(idx) {
                        s.voice = Some(vid.clone());
                        this.preview_meta.remove(&idx);
                        this.mark_script_dirty();
                        cx.notify();
                    }
                })),
            );
        }

        let mut emotion_pills = div().flex().items_center().flex_wrap().gap(px(5.0));
        for &(emo_id, emo_label, _) in EDGE_EMOTION_OPTIONS {
            let active = cur_emotion.eq_ignore_ascii_case(emo_id);
            let emo_owned = emo_id.to_string();
            emotion_pills = emotion_pills.child(
                studio_btn(
                    SharedString::from(format!(
                        "tune-emo-{}",
                        if emo_id.is_empty() { "auto" } else { emo_id }
                    )),
                    emo_label,
                    if active {
                        PillVariant::PrimaryGhost
                    } else {
                        PillVariant::Default
                    },
                    false,
                    p,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    if let Some(s) = this.segments.get_mut(idx) {
                        s.emotion = if emo_owned.is_empty() {
                            None
                        } else {
                            Some(emo_owned.clone())
                        };
                        this.preview_meta.remove(&idx);
                        this.mark_script_dirty();
                        cx.notify();
                    }
                })),
            );
        }

        Some(
            modal_shell(
                "tune-modal",
                440.0,
                &format!("Line #{} Voice & Speech Tuning", idx + 1),
                p,
                cx.listener(|this, _, _, cx| {
                    this.tuning_row_idx = None;
                    cx.notify();
                }),
                div()
                    .flex()
                    .flex_col()
                    .gap(px(12.0))
                    .when(supports_voice_picker(&self.tts_backend), |d| {
                        d.child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(6.0))
                                .child(
                                    div()
                                        .text_size(px(11.0))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(p.text_dim)
                                        .child("LINE VOICE OVERRIDE"),
                                )
                                .child(voice_pills),
                        )
                        .child(div().h(px(1.0)).bg(p.border))
                    })
                    .when(self.tts_backend == "edge", |d| {
                        d.child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(6.0))
                                .child(
                                    div()
                                        .text_size(px(11.0))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(p.text_dim)
                                        .child("EMOTION PRESET"),
                                )
                                .child(emotion_pills)
                                .child(
                                    div()
                                        .text_size(px(11.0))
                                        .text_color(p.text_muted)
                                        .child(edge_emotion_hint(Some(cur_emotion))),
                                ),
                        )
                        .child(div().h(px(1.0)).bg(p.border))
                    })
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(div().text_size(px(12.5)).child(format!(
                                "Speed delta: {}{}%",
                                if rate >= 0 { "+" } else { "" },
                                rate
                            )))
                            .child(
                                div()
                                    .flex()
                                    .gap(px(4.0))
                                    .child(
                                        studio_btn("tune-r-dec", "-5%", PillVariant::Default, rate <= -30, p)
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                if let Some(s) = this.segments.get_mut(idx) {
                                                    s.rate = Some((s.rate.unwrap_or(0) - 5).max(-30));
                                                    this.preview_meta.remove(&idx);
                                                    this.mark_script_dirty();
                                                    cx.notify();
                                                }
                                            })),
                                    )
                                    .child(
                                        studio_btn("tune-r-inc", "+5%", PillVariant::Default, rate >= 40, p)
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                if let Some(s) = this.segments.get_mut(idx) {
                                                    s.rate = Some((s.rate.unwrap_or(0) + 5).min(40));
                                                    this.preview_meta.remove(&idx);
                                                    this.mark_script_dirty();
                                                    cx.notify();
                                                }
                                            })),
                                    ),
                            ),
                    )
                    .when(self.tts_backend == "edge", |d| {
                        d.child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(div().text_size(px(12.5)).child(format!(
                                    "Pitch delta: {}{}Hz",
                                    if pitch >= 0 { "+" } else { "" },
                                    pitch
                                )))
                                .child(
                                    div()
                                        .flex()
                                        .gap(px(4.0))
                                        .child(
                                            studio_btn("tune-p-dec", "-2Hz", PillVariant::Default, pitch <= -20, p)
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    if let Some(s) = this.segments.get_mut(idx) {
                                                        s.pitch = Some((s.pitch.unwrap_or(0) - 2).max(-20));
                                                        this.preview_meta.remove(&idx);
                                                        this.mark_script_dirty();
                                                        cx.notify();
                                                    }
                                                })),
                                        )
                                        .child(
                                            studio_btn("tune-p-inc", "+2Hz", PillVariant::Default, pitch >= 20, p)
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    if let Some(s) = this.segments.get_mut(idx) {
                                                        s.pitch = Some((s.pitch.unwrap_or(0) + 2).min(20));
                                                        this.preview_meta.remove(&idx);
                                                        this.mark_script_dirty();
                                                        cx.notify();
                                                    }
                                                })),
                                        ),
                                ),
                        )
                    })
                    .child(
                        div()
                            .flex()
                            .justify_between()
                            .gap(px(8.0))
                            .child(
                                studio_btn("tune-reset", "Reset to Auto", PillVariant::Default, !has_override, p)
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        if let Some(s) = this.segments.get_mut(idx) {
                                            s.voice = None;
                                            s.rate = None;
                                            s.pitch = None;
                                            s.emotion = None;
                                            this.preview_meta.remove(&idx);
                                            this.mark_script_dirty();
                                            cx.notify();
                                        }
                                    })),
                            )
                            .child(
                                studio_btn_icon(
                                    "tune-preview",
                                    IconName::Play,
                                    "Preview Line",
                                    PillVariant::Primary,
                                    false,
                                    p,
                                )
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.preview_segment(idx, cx);
                                })),
                            ),
                    ),
            )
            .into_any_element(),
        )
    }

    fn render_logs_drawer(&self, p: &StudioPalette, cx: &mut Context<Self>) -> AnyElement {
        let mut lines_box = div()
            .id("logs-scroll")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .p(px(12.0))
            .bg(p.bg_root)
            .font_family(MONO_FONT_FAMILY)
            .flex()
            .flex_col()
            .gap(px(2.0))
            .text_size(px(11.5))
            .text_color(p.text_muted);

        if self.logs.is_empty() {
            lines_box = lines_box.child("Python & FFmpeg output will stream here when a stage runs…");
        } else {
            for line in self.logs.iter().rev().take(250).rev() {
                lines_box = lines_box.child(line.clone());
            }
        }

        div()
            .id("logs-drawer-wrap")
            .absolute()
            .inset_0()
            .bg(neutral_overlay(0.35))
            .flex()
            .flex_col()
            .justify_end()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.show_logs_drawer = false;
                    cx.notify();
                }),
            )
            .child(
                div()
                    .h(px(280.0))
                    .w_full()
                    .bg(p.bg_panel)
                    .border_t_1()
                    .border_color(p.border_bright)
                    .flex()
                    .flex_col()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(
                        div()
                            .h(px(42.0))
                            .px(px(14.0))
                            .border_b_1()
                            .border_color(p.border)
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .text_size(px(13.0))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .child("Pipeline Logs & Output"),
                                    )
                                    .when(!self.finished_subtitles.is_empty(), |d| {
                                        d.child(studio_tag(
                                            get_base_name(&self.finished_subtitles),
                                            p.info,
                                            p.info_bg,
                                            p.info_border,
                                        ))
                                    }),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.0))
                                    .child(
                                        studio_btn("logs-copy", "Copy", PillVariant::Default, self.logs.is_empty(), p)
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                cx.write_to_clipboard(ClipboardItem::new_string(
                                                    this.logs.join("\n"),
                                                ));
                                                this.status_label = "Copied logs to clipboard".into();
                                                cx.notify();
                                            })),
                                    )
                                    .child(
                                        studio_btn("logs-clear", "Clear", PillVariant::Default, self.logs.is_empty(), p)
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.logs.clear();
                                                cx.notify();
                                            })),
                                    )
                                    .child(
                                        studio_icon_btn("logs-close", "✕", PillVariant::Subtle, false, p)
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.show_logs_drawer = false;
                                                cx.notify();
                                            })),
                                    ),
                            ),
                    )
                    .child(lines_box),
            )
            .into_any_element()
    }

    fn render_batch_drawer(&self, p: &StudioPalette, cx: &mut Context<Self>) -> AnyElement {
        let total = self.batch_queue.len();
        let pending_enabled = self
            .batch_queue
            .iter()
            .filter(|i| i.enabled && i.status == BatchItemStatus::Pending)
            .count();
        let pending_all = self
            .batch_queue
            .iter()
            .filter(|i| i.status == BatchItemStatus::Pending)
            .count();
        let done = self
            .batch_queue
            .iter()
            .filter(|i| i.status == BatchItemStatus::Done)
            .count();
        let skipped = self
            .batch_queue
            .iter()
            .filter(|i| i.status == BatchItemStatus::Skipped)
            .count();
        let errors = self
            .batch_queue
            .iter()
            .filter(|i| i.status == BatchItemStatus::Error)
            .count();
        let finished_total = done + skipped;

        let active_item_frac = self
            .batch_queue
            .iter()
            .find(|i| i.status == BatchItemStatus::Running)
            .map(|item| {
                let sub = item.sub_fraction.unwrap_or(0.15).clamp(0.0, 1.0) as f32;
                match self.batch_mode.as_str() {
                    "prepare" => ((item.current_step.saturating_sub(1) as f32 + sub) / 2.0)
                        .clamp(0.05, 0.99),
                    "render" => ((item.current_step.saturating_sub(3) as f32 + sub) / 2.0)
                        .clamp(0.05, 0.99),
                    _ => ((item.current_step.saturating_sub(1) as f32 + sub) / 4.0)
                        .clamp(0.05, 0.99),
                }
            })
            .unwrap_or(0.0);

        let pct = if total == 0 {
            0.0
        } else {
            ((finished_total as f32 + active_item_frac) / total as f32).clamp(0.0, 1.0)
        };

        let eta_text = if self.batch_running {
            estimate_batch_eta_secs(&self.batch_queue, self.batch_item_elapsed_sec)
                .map(|secs| format!("ETA ~{}", format_elapsed_sec(secs)))
        } else {
            None
        };

        let option_chip = |id: &'static str, label: &'static str, active: bool, disabled: bool| {
            let (bg, border, fg, dot) = if active {
                (p.primary_bg, p.primary_border, p.primary, p.primary)
            } else {
                (p.bg_panel, p.border, p.text_dim, p.text_dim)
            };
            let mut chip = div()
                .id(id)
                .h(px(22.0))
                .px(px(7.0))
                .rounded(px(StudioTokens::RADIUS_SM))
                .border_1()
                .border_color(border)
                .bg(bg)
                .text_color(fg)
                .text_size(px(10.5))
                .font_weight(FontWeight::MEDIUM)
                .flex()
                .items_center()
                .gap(px(5.0))
                .whitespace_nowrap()
                .child(
                    div()
                        .size(px(6.0))
                        .rounded(px(999.0))
                        .bg(dot)
                        .opacity(if active { 1.0 } else { 0.45 }),
                )
                .child(label);
            if disabled {
                chip = chip.opacity(0.5);
            } else {
                chip = chip.cursor_pointer().hover(|s| s.bg(p.bg_hover));
            }
            chip
        };

        let filtered_indices: Vec<usize> = self
            .batch_queue
            .iter()
            .enumerate()
            .filter(|(_, item)| match self.batch_filter {
                BatchFilter::All => true,
                BatchFilter::Pending => {
                    matches!(item.status, BatchItemStatus::Pending | BatchItemStatus::Running)
                }
                BatchFilter::Done => {
                    matches!(item.status, BatchItemStatus::Done | BatchItemStatus::Skipped)
                }
                BatchFilter::Failed => item.status == BatchItemStatus::Error,
            })
            .map(|(i, _)| i)
            .collect();

        let mut list = div()
            .id("batch-list-scroll")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .p(px(12.0))
            .flex()
            .flex_col()
            .gap(px(8.0));

        if self.batch_queue.is_empty() {
            list = list.child(
                div()
                    .py(px(40.0))
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap(px(8.0))
                    .child(
                        div()
                            .text_size(px(13.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child("No episodes queued yet"),
                    )
                    .child(
                        div()
                            .text_size(px(12.0))
                            .text_color(p.text_dim)
                            .text_center()
                            .max_w(px(360.0))
                            .child("Click Import Folder, add individual clips, or drag & drop a folder of videos anywhere onto the window."),
                    )
                    .child(
                        studio_btn("batch-empty-imp", "Import Folder", PillVariant::Primary, false, p)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.import_batch_folder(cx);
                            })),
                    ),
            );
        } else if filtered_indices.is_empty() {
            list = list.child(
                div()
                    .py(px(32.0))
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap(px(6.0))
                    .child(
                        div()
                            .text_size(px(12.5))
                            .text_color(p.text_dim)
                            .child("No episodes match this filter"),
                    )
                    .child(
                        studio_btn("batch-flt-reset", "Show All", PillVariant::Default, false, p)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.batch_filter = BatchFilter::All;
                                cx.notify();
                            })),
                    ),
            );
        } else {
            let allow_reorder = !self.batch_running && self.batch_filter == BatchFilter::All;
            let last_idx = total.saturating_sub(1);

            for idx in filtered_indices {
                let item = &self.batch_queue[idx];
                let is_loaded = self.video_path == item.video_path;
                let is_running_item = item.status == BatchItemStatus::Running;
                let item_clone = item.clone();
                let id_toggle = item.id.clone();
                let id_up = item.id.clone();
                let id_down = item.id.clone();
                let id_retry = item.id.clone();
                let id_rm = item.id.clone();

                let has_prepared = find_prepared_translated_json(
                    &item.video_path,
                    item.translated_json.as_deref(),
                )
                .is_some();

                let sidecar_ext = item
                    .sidecar_subtitle
                    .as_deref()
                    .and_then(|s| std::path::Path::new(s).extension())
                    .and_then(|e| e.to_str())
                    .map(|e| e.to_ascii_uppercase());

                let reveal_target = if self.batch_mode == "prepare" {
                    item.translated_json
                        .clone()
                        .unwrap_or_else(|| item.output_path.clone())
                } else {
                    item.output_path.clone()
                };

                let target_preview = if self.batch_mode == "prepare" {
                    item.translated_json
                        .as_deref()
                        .map(get_base_name)
                        .unwrap_or_else(|| {
                            let stem = std::path::Path::new(&item.video_path)
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .unwrap_or("script");
                            format!("{stem}_translated_km.json")
                        })
                } else {
                    get_base_name(&item.output_path)
                };

                let status_tag = match item.status {
                    BatchItemStatus::Pending if !item.enabled => {
                        studio_tag("Off", p.text_dim, p.bg_panel, p.border)
                    }
                    BatchItemStatus::Pending => {
                        studio_tag("Pending", p.text_dim, p.bg_panel, p.border)
                    }
                    BatchItemStatus::Running => {
                        let step_lbl = if item.current_step > 0 {
                            format!(
                                "M{} · {}",
                                item.current_step,
                                format_elapsed_sec(self.batch_item_elapsed_sec)
                            )
                        } else {
                            format!("Running · {}", format_elapsed_sec(self.batch_item_elapsed_sec))
                        };
                        studio_tag(step_lbl, p.primary, p.primary_bg, p.primary_border)
                    }
                    BatchItemStatus::Done => {
                        studio_tag("Done ✓", p.success, p.success_bg, p.success_border)
                    }
                    BatchItemStatus::Skipped => {
                        studio_tag("Skipped", p.info, p.info_bg, p.info_border)
                    }
                    BatchItemStatus::Error => {
                        studio_tag("Failed", p.error, p.error_bg, p.error_border)
                    }
                };

                let meta_str = match (format_file_size(item.size_bytes), item.elapsed_secs) {
                    (sz, Some(secs)) if !sz.is_empty() && secs > 0 => {
                        format!("{sz} · {}", format_elapsed_sec(secs))
                    }
                    (sz, _) if !sz.is_empty() => sz,
                    (_, Some(secs)) if secs > 0 => format_elapsed_sec(secs),
                    _ => String::new(),
                };

                let item_progress_frac = if is_running_item {
                    let sub = item.sub_fraction.unwrap_or(0.15).clamp(0.0, 1.0) as f32;
                    let f = match self.batch_mode.as_str() {
                        "prepare" => (item.current_step.saturating_sub(1) as f32 + sub) / 2.0,
                        "render" => (item.current_step.saturating_sub(3) as f32 + sub) / 2.0,
                        _ => (item.current_step.saturating_sub(1) as f32 + sub) / 4.0,
                    };
                    Some(f.clamp(0.05, 0.99))
                } else {
                    None
                };

                let live_line = if is_running_item {
                    let stage = item
                        .stage_label
                        .as_deref()
                        .unwrap_or("Processing episode…");
                    if let Some(ref detail) = item.stage_detail {
                        Some(format!("{stage} — {detail}"))
                    } else {
                        Some(stage.to_string())
                    }
                } else {
                    None
                };

                let err_summary: Option<String> = if item.status == BatchItemStatus::Error {
                    item.error.as_deref().map(|raw| {
                        let picked = raw
                            .lines()
                            .rev()
                            .find(|l| !l.trim().is_empty())
                            .unwrap_or(raw)
                            .trim();
                        if picked.chars().count() > 140 {
                            let trunc: String = picked.chars().take(139).collect();
                            format!("{trunc}…")
                        } else {
                            picked.to_string()
                        }
                    })
                } else {
                    None
                };

                list = list.child(
                    studio_card(p)
                        .when(is_running_item || is_loaded, |d| {
                            d.border_color(p.primary_border)
                        })
                        .when(item.status == BatchItemStatus::Error, |d| {
                            d.border_color(p.error_border)
                        })
                        .when(!item.enabled && !is_running_item, |d| d.opacity(0.55))
                        .flex()
                        .flex_col()
                        .gap(px(6.0))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap(px(8.0))
                                // Left: enable checkbox
                                .child(with_tooltip(
                                    div()
                                        .id(SharedString::from(format!("bi-chk-{idx}")))
                                        .size(px(16.0))
                                        .rounded(px(4.0))
                                        .border_1()
                                        .border_color(if item.enabled {
                                            p.primary_border
                                        } else {
                                            p.border_bright
                                        })
                                        .bg(if item.enabled {
                                            p.primary_bg
                                        } else {
                                            p.bg_panel
                                        })
                                        .text_color(p.primary)
                                        .text_size(px(10.5))
                                        .font_weight(FontWeight::BOLD)
                                        .flex_shrink_0()
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .when(!is_running_item, |d| {
                                            d.cursor_pointer().hover(|s| s.bg(p.bg_hover))
                                        })
                                        .child(if item.enabled { "✓" } else { "" })
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.toggle_batch_item_enabled(&id_toggle, cx);
                                        })),
                                    "Include or exclude this episode from batch run",
                                ))
                                // Center: title, badges, output preview
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .flex()
                                        .flex_col()
                                        .gap(px(3.0))
                                        .child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .gap(px(5.0))
                                                .child(studio_tag(
                                                    format!("Ep {}", idx + 1),
                                                    if is_loaded { p.info } else { p.text_muted },
                                                    p.bg_panel,
                                                    p.border,
                                                ))
                                                .when_some(item.relative_dir.clone(), |d, rel| {
                                                    d.child(studio_tag(
                                                        rel,
                                                        p.text_dim,
                                                        p.bg_panel,
                                                        p.border,
                                                    ))
                                                })
                                                .child(
                                                    div()
                                                        .flex_1()
                                                        .min_w_0()
                                                        .overflow_hidden()
                                                        .text_ellipsis()
                                                        .whitespace_nowrap()
                                                        .text_size(px(12.5))
                                                        .font_weight(FontWeight::MEDIUM)
                                                        .child(item.name.clone()),
                                                )
                                                .when(
                                                    self.batch_use_sidecars
                                                        && self.batch_mode != "render"
                                                        && sidecar_ext.is_some(),
                                                    |d| {
                                                        d.child(studio_tag(
                                                            sidecar_ext.clone().unwrap_or_default(),
                                                            p.cyan,
                                                            p.cyan_bg,
                                                            p.info_border,
                                                        ))
                                                    },
                                                )
                                                .when(self.batch_mode == "render", |d| {
                                                    if has_prepared {
                                                        d.child(studio_tag(
                                                            "Script ✓",
                                                            p.success,
                                                            p.success_bg,
                                                            p.success_border,
                                                        ))
                                                    } else {
                                                        d.child(studio_tag(
                                                            "No Script",
                                                            p.warning,
                                                            p.warning_bg,
                                                            p.warning_border,
                                                        ))
                                                    }
                                                })
                                                .when(!meta_str.is_empty(), |d| {
                                                    d.child(
                                                        div()
                                                            .flex_shrink_0()
                                                            .font_family(MONO_FONT_FAMILY)
                                                            .text_size(px(10.0))
                                                            .text_color(p.text_dim)
                                                            .child(meta_str.clone()),
                                                    )
                                                }),
                                        )
                                        .child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .gap(px(6.0))
                                                .child(
                                                    div()
                                                        .flex_1()
                                                        .min_w_0()
                                                        .overflow_hidden()
                                                        .text_ellipsis()
                                                        .whitespace_nowrap()
                                                        .text_size(px(11.0))
                                                        .text_color(p.text_dim)
                                                        .child(format!("→ {target_preview}")),
                                                )
                                                .child(status_tag),
                                        ),
                                )
                                // Right: reorder & item actions
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(3.0))
                                        .flex_shrink_0()
                                        .when(allow_reorder && total > 1, |d| {
                                            d.child(
                                                studio_icon_btn(
                                                    SharedString::from(format!("bi-up-{idx}")),
                                                    "↑",
                                                    PillVariant::Subtle,
                                                    idx == 0,
                                                    p,
                                                )
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.move_batch_item(&id_up, -1, cx);
                                                })),
                                            )
                                            .child(
                                                studio_icon_btn(
                                                    SharedString::from(format!("bi-dn-{idx}")),
                                                    "↓",
                                                    PillVariant::Subtle,
                                                    idx == last_idx,
                                                    p,
                                                )
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.move_batch_item(&id_down, 1, cx);
                                                })),
                                            )
                                        })
                                        .child(with_tooltip(
                                            studio_icon_btn(
                                                SharedString::from(format!("bi-open-{idx}")),
                                                "▶",
                                                if is_loaded {
                                                    PillVariant::PrimaryGhost
                                                } else {
                                                    PillVariant::Default
                                                },
                                                self.running && is_running_item,
                                                p,
                                            )
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                this.open_video_file(
                                                    item_clone.video_path.clone(),
                                                    cx,
                                                );
                                                if let Some(tj) = find_prepared_translated_json(
                                                    &item_clone.video_path,
                                                    item_clone.translated_json.as_deref(),
                                                ) {
                                                    this.load_translated_json_from_path(tj, cx);
                                                }
                                                if matches!(
                                                    item_clone.status,
                                                    BatchItemStatus::Done
                                                        | BatchItemStatus::Skipped
                                                ) && std::path::Path::new(&item_clone.output_path)
                                                    .is_file()
                                                {
                                                    this.finished_video =
                                                        item_clone.output_path.clone();
                                                }
                                                this.show_batch_drawer = false;
                                                cx.notify();
                                            })),
                                            "Open episode in editor",
                                        ))
                                        .when(
                                            matches!(
                                                item.status,
                                                BatchItemStatus::Done | BatchItemStatus::Skipped
                                            ),
                                            |d| {
                                                d.child(with_tooltip(
                                                    studio_icon_btn(
                                                        SharedString::from(format!("bi-rev-{idx}")),
                                                        "↗",
                                                        PillVariant::Default,
                                                        false,
                                                        p,
                                                    )
                                                    .on_click(cx.listener(move |this, _, _, cx| {
                                                        if let Err(e) =
                                                            backend::reveal_in_file_manager(
                                                                &reveal_target,
                                                            )
                                                        {
                                                            this.error_msg = e;
                                                            cx.notify();
                                                        }
                                                    })),
                                                    "Reveal output in file manager",
                                                ))
                                            },
                                        )
                                        .when(
                                            matches!(
                                                item.status,
                                                BatchItemStatus::Done
                                                    | BatchItemStatus::Skipped
                                                    | BatchItemStatus::Error
                                            ) && !self.batch_running,
                                            |d| {
                                                d.child(with_tooltip(
                                                    studio_icon_btn(
                                                        SharedString::from(format!("bi-ret-{idx}")),
                                                        "↺",
                                                        PillVariant::Default,
                                                        false,
                                                        p,
                                                    )
                                                    .on_click(cx.listener(move |this, _, _, cx| {
                                                        if let Some(it) = this
                                                            .batch_queue
                                                            .iter_mut()
                                                            .find(|x| x.id == id_retry)
                                                        {
                                                            it.status = BatchItemStatus::Pending;
                                                            it.enabled = true;
                                                            it.error = None;
                                                            this.save_batch_queue_state();
                                                            cx.notify();
                                                        }
                                                    })),
                                                    "Queue again (re-run episode)",
                                                ))
                                            },
                                        )
                                        .child(
                                            studio_icon_btn(
                                                SharedString::from(format!("bi-rm-{idx}")),
                                                "✕",
                                                PillVariant::DangerGhost,
                                                is_running_item,
                                                p,
                                            )
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                if !is_running_item {
                                                    this.batch_queue.retain(|x| x.id != id_rm);
                                                    this.save_batch_queue_state();
                                                    cx.notify();
                                                }
                                            })),
                                        ),
                                ),
                        )
                        // Active episode live progress & stage strip
                        .when_some(item_progress_frac, |d, frac| {
                            d.child(
                                div()
                                    .pt(px(2.0))
                                    .flex()
                                    .flex_col()
                                    .gap(px(4.0))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .justify_between()
                                            .gap(px(8.0))
                                            .child(
                                                div()
                                                    .flex_1()
                                                    .min_w_0()
                                                    .overflow_hidden()
                                                    .text_ellipsis()
                                                    .whitespace_nowrap()
                                                    .text_size(px(11.0))
                                                    .text_color(p.primary)
                                                    .child(live_line.clone().unwrap_or_default()),
                                            )
                                            .child(
                                                div()
                                                    .font_family(MONO_FONT_FAMILY)
                                                    .text_size(px(10.5))
                                                    .text_color(p.text_muted)
                                                    .child(format!("{}%", (frac * 100.0).round() as u32)),
                                            ),
                                    )
                                    .child(studio_bar(frac, p.primary, p.border_bright, 4.0)),
                            )
                        })
                        // Visible per-episode error banner with quick Logs shortcut
                        .when_some(err_summary, |d, err_text| {
                            d.child(
                                div()
                                    .px(px(8.0))
                                    .py(px(5.0))
                                    .rounded(px(StudioTokens::RADIUS_SM))
                                    .bg(p.error_bg)
                                    .border_1()
                                    .border_color(p.error_border)
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .flex_1()
                                            .min_w_0()
                                            .text_size(px(11.0))
                                            .text_color(p.error)
                                            .child(err_text),
                                    )
                                    .child(
                                        studio_btn(
                                            SharedString::from(format!("bi-err-log-{idx}")),
                                            "Logs",
                                            PillVariant::DangerGhost,
                                            false,
                                            p,
                                        )
                                        .h(px(20.0))
                                        .px(px(6.0))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.show_logs_drawer = true;
                                            cx.notify();
                                        })),
                                    ),
                            )
                        }),
                );
            }
        }

        let stopping = self.batch_stop.load(Ordering::Acquire);

        div()
            .id("batch-drawer-bg")
            .absolute()
            .inset_0()
            .bg(neutral_overlay(0.4))
            .flex()
            .justify_end()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.show_batch_drawer = false;
                    cx.notify();
                }),
            )
            .child(
                div()
                    .w(px(600.0))
                    .h_full()
                    .bg(p.bg_panel)
                    .border_l_1()
                    .border_color(p.border_bright)
                    .flex()
                    .flex_col()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    // Header
                    .child(
                        div()
                            .h(px(48.0))
                            .px(px(14.0))
                            .border_b_1()
                            .border_color(p.border)
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .text_size(px(13.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .child("Batch Folder Queue"),
                                    )
                                    .when(total > 0, |d| {
                                        d.child(studio_tag(
                                            format!("{total} ep"),
                                            p.info,
                                            p.info_bg,
                                            p.info_border,
                                        ))
                                    }),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(5.0))
                                    .child(
                                        studio_btn_icon(
                                            "batch-imp-dir",
                                            IconName::FolderOpen,
                                            "Import Folder",
                                            PillVariant::Default,
                                            self.batch_running,
                                            p,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            if !this.batch_running {
                                                this.import_batch_folder(cx);
                                            }
                                        })),
                                    )
                                    .child(
                                        studio_btn(
                                            "batch-add-vids",
                                            "+ Videos",
                                            PillVariant::Default,
                                            self.batch_running,
                                            p,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            if !this.batch_running {
                                                this.add_batch_videos(cx);
                                            }
                                        })),
                                    )
                                    .child(
                                        studio_icon_btn("batch-close", "✕", PillVariant::Subtle, false, p)
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.show_batch_drawer = false;
                                                cx.notify();
                                            })),
                                    ),
                            ),
                    )
                    // Settings bar
                    .child(
                        div()
                            .p(px(12.0))
                            .border_b_1()
                            .border_color(p.border)
                            .bg(p.bg_elevated)
                            .flex()
                            .flex_col()
                            .gap(px(8.0))
                            // Mode row (3-way segmented control)
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .text_size(px(12.0))
                                            .font_weight(FontWeight::MEDIUM)
                                            .child("Pipeline Mode"),
                                    )
                                    .child(
                                        div()
                                            .p(px(2.0))
                                            .rounded(px(7.0))
                                            .bg(p.bg_segmented)
                                            .flex()
                                            .gap(px(2.0))
                                            .child(
                                                studio_segment_item(
                                                    "bm-full",
                                                    "Full Dub (M1–M4)",
                                                    self.batch_mode == "full",
                                                    self.batch_running,
                                                    p,
                                                )
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.set_batch_mode("full", cx);
                                                })),
                                            )
                                            .child(
                                                studio_segment_item(
                                                    "bm-prep",
                                                    "Prepare (M1–M2)",
                                                    self.batch_mode == "prepare",
                                                    self.batch_running,
                                                    p,
                                                )
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.set_batch_mode("prepare", cx);
                                                })),
                                            )
                                            .child(
                                                studio_segment_item(
                                                    "bm-rend",
                                                    "Render Prepared (M3–M4)",
                                                    self.batch_mode == "render",
                                                    self.batch_running,
                                                    p,
                                                )
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.set_batch_mode("render", cx);
                                                })),
                                            ),
                                    ),
                            )
                            // Output Folder row
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .text_size(px(12.0))
                                            .font_weight(FontWeight::MEDIUM)
                                            .child("Output Folder"),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(5.0))
                                            .child(
                                                div()
                                                    .max_w(px(210.0))
                                                    .overflow_hidden()
                                                    .text_ellipsis()
                                                    .whitespace_nowrap()
                                                    .text_size(px(11.5))
                                                    .text_color(p.text_dim)
                                                    .child(if self.batch_output_dir.is_empty() {
                                                        "Same as source video".to_string()
                                                    } else {
                                                        get_base_name(&self.batch_output_dir)
                                                    }),
                                            )
                                            .child(
                                                studio_btn(
                                                    "bm-out-dir",
                                                    "Choose",
                                                    PillVariant::Default,
                                                    self.batch_running,
                                                    p,
                                                )
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    if !this.batch_running {
                                                        this.pick_batch_output_dir(cx);
                                                    }
                                                })),
                                            )
                                            .when(!self.batch_output_dir.is_empty() || total > 0, |d| {
                                                d.child(with_tooltip(
                                                    studio_btn(
                                                        "bm-out-open",
                                                        "Open ↗",
                                                        PillVariant::Default,
                                                        false,
                                                        p,
                                                    )
                                                    .on_click(cx.listener(|this, _, _, cx| {
                                                        this.open_batch_output_folder(cx);
                                                    })),
                                                    "Open output folder in file manager",
                                                ))
                                            })
                                            .when(!self.batch_output_dir.is_empty(), |d| {
                                                d.child(
                                                    studio_btn(
                                                        "bm-out-clr",
                                                        "Reset",
                                                        PillVariant::Subtle,
                                                        self.batch_running,
                                                        p,
                                                    )
                                                    .on_click(cx.listener(|this, _, _, cx| {
                                                        if !this.batch_running {
                                                            this.batch_output_dir.clear();
                                                            this.rebuild_batch_output_paths();
                                                            this.sync_batch_existing_statuses();
                                                            this.save_batch_queue_state();
                                                            cx.notify();
                                                        }
                                                    })),
                                                )
                                            }),
                                    ),
                            )
                            // Smart batch option chips
                            .child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .items_center()
                                    .gap(px(5.0))
                                    .child(with_tooltip(
                                        option_chip(
                                            "bm-opt-sub",
                                            "Subfolders",
                                            self.batch_include_subfolders,
                                            self.batch_running,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            if !this.batch_running {
                                                this.batch_include_subfolders =
                                                    !this.batch_include_subfolders;
                                                this.save_batch_queue_state();
                                                cx.notify();
                                            }
                                        })),
                                        "Include nested subfolders when importing a folder & mirror folder layout in output dir",
                                    ))
                                    .child(with_tooltip(
                                        option_chip(
                                            "bm-opt-skip",
                                            "Skip Existing",
                                            self.batch_skip_existing,
                                            self.batch_running,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            if !this.batch_running {
                                                this.batch_skip_existing =
                                                    !this.batch_skip_existing;
                                                this.sync_batch_existing_statuses();
                                                this.save_batch_queue_state();
                                                cx.notify();
                                            }
                                        })),
                                        "Automatically skip episodes whose dubbed video or prepared script already exists",
                                    ))
                                    .child(with_tooltip(
                                        option_chip(
                                            "bm-opt-sidecar",
                                            "Sidecar Subs",
                                            self.batch_use_sidecars,
                                            self.batch_running,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            if !this.batch_running {
                                                this.batch_use_sidecars =
                                                    !this.batch_use_sidecars;
                                                this.save_batch_queue_state();
                                                cx.notify();
                                            }
                                        })),
                                        "Auto-use matching .srt / .ass / .vtt next to each video to skip Whisper ASR",
                                    ))
                                    .child(with_tooltip(
                                        option_chip(
                                            "bm-opt-retry",
                                            "Auto-Retry 1×",
                                            self.batch_auto_retry,
                                            self.batch_running,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            if !this.batch_running {
                                                this.batch_auto_retry = !this.batch_auto_retry;
                                                this.save_batch_queue_state();
                                                cx.notify();
                                            }
                                        })),
                                        "Retry once automatically after 4s on transient network or rate-limit errors",
                                    ))
                                    .child(with_tooltip(
                                        option_chip(
                                            "bm-opt-voices",
                                            "Auto Voices",
                                            self.batch_per_episode_auto_voices,
                                            self.batch_running,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            if !this.batch_running {
                                                this.batch_per_episode_auto_voices =
                                                    !this.batch_per_episode_auto_voices;
                                                this.save_batch_queue_state();
                                                cx.notify();
                                            }
                                        })),
                                        "Match speaker voices cleanly per episode instead of inheriting the open video's SPEAKER_00 override",
                                    )),
                            )
                            // Progress + ETA + filter row
                            .when(total > 0, |d| {
                                let status_summary = if skipped > 0 {
                                    format!(
                                        "{pending_enabled} queued · {done} done · {skipped} skipped · {errors} failed"
                                    )
                                } else {
                                    format!(
                                        "{pending_enabled} queued · {done} done · {errors} failed"
                                    )
                                };
                                let right_summary = match (self.batch_running, eta_text.as_deref()) {
                                    (true, Some(eta)) => format!(
                                        "{} · {eta} · {finished_total}/{total}",
                                        format_elapsed_sec(self.run_elapsed_sec)
                                    ),
                                    (true, None) => format!(
                                        "{} · {finished_total}/{total}",
                                        format_elapsed_sec(self.run_elapsed_sec)
                                    ),
                                    _ => format!("{finished_total}/{total}"),
                                };
                                d.child(
                                    div()
                                        .flex()
                                        .flex_col()
                                        .gap(px(5.0))
                                        .child(
                                            div()
                                                .flex()
                                                .justify_between()
                                                .items_center()
                                                .text_size(px(11.0))
                                                .text_color(p.text_muted)
                                                .child(status_summary)
                                                .child(
                                                    div()
                                                        .font_family(MONO_FONT_FAMILY)
                                                        .text_size(px(10.5))
                                                        .child(right_summary),
                                                ),
                                        )
                                        .child(studio_bar(pct, p.primary, p.border_bright, 5.0))
                                        .child(
                                            div()
                                                .pt(px(2.0))
                                                .flex()
                                                .items_center()
                                                .justify_between()
                                                .child(
                                                    div()
                                                        .flex()
                                                        .items_center()
                                                        .gap(px(4.0))
                                                        .child(
                                                            studio_segment_item(
                                                                "bf-all",
                                                                format!("All ({total})"),
                                                                self.batch_filter == BatchFilter::All,
                                                                false,
                                                                p,
                                                            )
                                                            .on_click(cx.listener(|this, _, _, cx| {
                                                                this.batch_filter = BatchFilter::All;
                                                                cx.notify();
                                                            })),
                                                        )
                                                        .child(
                                                            studio_segment_item(
                                                                "bf-pend",
                                                                format!("Pending ({pending_all})"),
                                                                self.batch_filter
                                                                    == BatchFilter::Pending,
                                                                false,
                                                                p,
                                                            )
                                                            .on_click(cx.listener(|this, _, _, cx| {
                                                                this.batch_filter =
                                                                    BatchFilter::Pending;
                                                                cx.notify();
                                                            })),
                                                        )
                                                        .child(
                                                            studio_segment_item(
                                                                "bf-done",
                                                                format!("Done ({finished_total})"),
                                                                self.batch_filter == BatchFilter::Done,
                                                                false,
                                                                p,
                                                            )
                                                            .on_click(cx.listener(|this, _, _, cx| {
                                                                this.batch_filter = BatchFilter::Done;
                                                                cx.notify();
                                                            })),
                                                        )
                                                        .when(errors > 0 || self.batch_filter == BatchFilter::Failed, |dd| {
                                                            dd.child(
                                                                studio_segment_item(
                                                                    "bf-fail",
                                                                    format!("Failed ({errors})"),
                                                                    self.batch_filter
                                                                        == BatchFilter::Failed,
                                                                    false,
                                                                    p,
                                                                )
                                                                .on_click(cx.listener(
                                                                    |this, _, _, cx| {
                                                                        this.batch_filter =
                                                                            BatchFilter::Failed;
                                                                        cx.notify();
                                                                    },
                                                                )),
                                                            )
                                                        }),
                                                )
                                                .when(self.batch_running || errors > 0, |dd| {
                                                    dd.child(
                                                        studio_btn_icon(
                                                            "bm-view-logs",
                                                            IconName::Terminal,
                                                            "Live Logs",
                                                            PillVariant::Subtle,
                                                            false,
                                                            p,
                                                        )
                                                        .on_click(cx.listener(|this, _, _, cx| {
                                                            this.show_logs_drawer = true;
                                                            cx.notify();
                                                        })),
                                                    )
                                                }),
                                        ),
                                )
                            }),
                    )
                    .child(list)
                    // Footer
                    .child(
                        div()
                            .h(px(50.0))
                            .px(px(14.0))
                            .border_t_1()
                            .border_color(p.border)
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .flex()
                                    .gap(px(6.0))
                                    .when(self.batch_running, |d| {
                                        d.child(
                                            studio_btn(
                                                "bm-stop-after",
                                                if stopping {
                                                    "Stopping After Current…"
                                                } else {
                                                    "Stop After Current"
                                                },
                                                PillVariant::Default,
                                                stopping,
                                                p,
                                            )
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.batch_stop.store(true, Ordering::Release);
                                                cx.notify();
                                            })),
                                        )
                                        .child(
                                            studio_btn(
                                                "bm-cancel-now",
                                                "Cancel Now",
                                                PillVariant::Danger,
                                                false,
                                                p,
                                            )
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.cancel_batch_now(cx);
                                            })),
                                        )
                                    })
                                    .when(!self.batch_running, |d| {
                                        d.child(
                                            studio_btn(
                                                "bm-start",
                                                format!("⚡ Start Batch ({pending_enabled})"),
                                                PillVariant::Primary,
                                                self.running || pending_enabled == 0,
                                                p,
                                            )
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.start_batch(cx);
                                            })),
                                        )
                                        .when(errors > 0, |dd| {
                                            dd.child(
                                                studio_btn(
                                                    "bm-retry-err",
                                                    format!("Retry Failed ({errors})"),
                                                    PillVariant::Default,
                                                    false,
                                                    p,
                                                )
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    for it in &mut this.batch_queue {
                                                        if it.status == BatchItemStatus::Error {
                                                            it.status = BatchItemStatus::Pending;
                                                            it.enabled = true;
                                                            it.error = None;
                                                        }
                                                    }
                                                    this.save_batch_queue_state();
                                                    cx.notify();
                                                })),
                                            )
                                        })
                                    }),
                            )
                            .child(
                                div()
                                    .flex()
                                    .gap(px(6.0))
                                    .when(finished_total > 0 && !self.batch_running, |d| {
                                        d.child(
                                            studio_btn(
                                                "bm-clr-done",
                                                "Clear Done",
                                                PillVariant::Default,
                                                false,
                                                p,
                                            )
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.batch_queue.retain(|x| {
                                                    !matches!(
                                                        x.status,
                                                        BatchItemStatus::Done
                                                            | BatchItemStatus::Skipped
                                                    )
                                                });
                                                this.save_batch_queue_state();
                                                cx.notify();
                                            })),
                                        )
                                    })
                                    .when(total > 0 && !self.batch_running, |d| {
                                        d.child(
                                            studio_btn(
                                                "bm-clr-all",
                                                "Clear All",
                                                PillVariant::DangerGhost,
                                                false,
                                                p,
                                            )
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.batch_queue.clear();
                                                this.batch_filter = BatchFilter::All;
                                                this.save_batch_queue_state();
                                                cx.notify();
                                            })),
                                        )
                                    }),
                            ),
                    ),
            )
            .into_any_element()
    }

    fn render_manual_translate_modal(
        &self,
        p: &StudioPalette,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        const BATCH: usize = 50;
        let total = self.segments.len();
        let translated_cnt = self
            .segments
            .iter()
            .filter(|s| !s.km_text.trim().is_empty())
            .count();
        let spk_cnt = self.speakers().len();
        let batch_count = total.div_ceil(BATCH);
        let (range_start, range_end) = self.manual_translate_range();

        let mut batch_pills = div().flex().items_center().flex_wrap().gap(px(5.0)).child(
            studio_btn(
                "mt-batch-all",
                format!("All (1–{total})"),
                if self.manual_translate_batch_idx == 0 {
                    PillVariant::PrimaryGhost
                } else {
                    PillVariant::Default
                },
                total == 0,
                p,
            )
            .on_click(cx.listener(|this, _, _, cx| {
                this.manual_translate_batch_idx = 0;
                cx.notify();
            })),
        );

        if batch_count > 1 {
            for b in 1..=batch_count {
                let s = (b - 1) * BATCH + 1;
                let e = (b * BATCH).min(total);
                let active = self.manual_translate_batch_idx == b;
                let batch_done = self.segments[(s - 1)..e]
                    .iter()
                    .all(|seg| !seg.km_text.trim().is_empty());
                batch_pills = batch_pills.child(
                    studio_btn(
                        SharedString::from(format!("mt-batch-{b}")),
                        if batch_done {
                            format!("{s}–{e} ✓")
                        } else {
                            format!("{s}–{e}")
                        },
                        if active {
                            PillVariant::PrimaryGhost
                        } else if batch_done {
                            PillVariant::SuccessGhost
                        } else {
                            PillVariant::Default
                        },
                        false,
                        p,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.manual_translate_batch_idx = b;
                        cx.notify();
                    })),
                );
            }
        }

        let is_dubbing_fit =
            self.manual_translate_prompt_mode == ManualTranslatePromptMode::DubbingFit;
        let mode_pills = div()
            .flex()
            .flex_col()
            .gap(px(4.0))
            .child(
                div()
                    .flex()
                    .items_center()
                    .flex_wrap()
                    .gap(px(5.0))
                    .child(
                        studio_btn(
                            "mt-mode-full",
                            "Full Meaning",
                            if !is_dubbing_fit {
                                PillVariant::PrimaryGhost
                            } else {
                                PillVariant::Default
                            },
                            false,
                            p,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.manual_translate_prompt_mode =
                                ManualTranslatePromptMode::FullMeaning;
                            cx.notify();
                        })),
                    )
                    .child(
                        studio_btn(
                            "mt-mode-fit",
                            "Timing-Aware (Dubbing Fit)",
                            if is_dubbing_fit {
                                PillVariant::PrimaryGhost
                            } else {
                                PillVariant::Default
                            },
                            false,
                            p,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.manual_translate_prompt_mode =
                                ManualTranslatePromptMode::DubbingFit;
                            cx.notify();
                        })),
                    ),
            )
            .child(
                div()
                    .text_size(px(11.0))
                    .text_color(p.text_muted)
                    .child(if is_dubbing_fit {
                        "Preserves full meaning first, with soft (Xs) slot pacing hints (~14–18 Khmer chars/sec) for tighter dubbing sync."
                    } else {
                        "Preserves complete meaning & details — omits (Xs) duration tags so ChatGPT/Gemini/Claude won't over-shorten lines."
                    }),
            );

        let preview_lines: Vec<String> = self
            .segments
            .get(range_start..range_end)
            .unwrap_or(&[])
            .iter()
            .take(4)
            .enumerate()
            .map(|(i, s)| {
                let txt = if !s.source_text.trim().is_empty() {
                    s.source_text.trim()
                } else {
                    s.km_text.trim()
                };
                if is_dubbing_fit {
                    let dur = (s.end - s.start).max(0.2);
                    format!("[{}] ({dur:.1}s) {txt}", range_start + i + 1)
                } else {
                    format!("[{}] {txt}", range_start + i + 1)
                }
            })
            .collect();

        let body = div()
            .flex()
            .flex_col()
            .gap(px(12.0))
            // Status summary + speaker preservation guarantee
            .child(
                div()
                    .p(px(10.0))
                    .rounded(px(6.0))
                    .bg(p.bg_elevated)
                    .border_1()
                    .border_color(p.border)
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.0))
                    .child(
                        div()
                            .text_size(px(12.0))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(p.text_main)
                            .child(format!("{translated_cnt}/{total} lines translated")),
                    )
                    .child(studio_tag(
                        format!(
                            "{spk_cnt} speaker{} & voices preserved",
                            if spk_cnt == 1 { "" } else { "s" }
                        ),
                        p.success,
                        p.success_bg,
                        p.success_border,
                    )),
            )
            // Step 1: Pick chunk & copy / export
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(7.0))
                    .child(
                        div()
                            .text_size(px(11.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(p.text_dim)
                            .child("STEP 1 · COPY OR EXPORT FOR BROWSER (CHATGPT / GEMINI / CLAUDE)"),
                    )
                    .child(mode_pills)
                    .child(batch_pills)
                    .when(!preview_lines.is_empty(), |d| {
                        d.child(
                            div()
                                .p(px(8.0))
                                .rounded(px(5.0))
                                .bg(p.bg_root)
                                .border_1()
                                .border_color(p.border)
                                .font_family(MONO_FONT_FAMILY)
                                .text_size(px(10.5))
                                .text_color(p.text_muted)
                                .flex()
                                .flex_col()
                                .gap(px(2.0))
                                .children(preview_lines.into_iter().map(|ln| {
                                    div()
                                        .overflow_hidden()
                                        .text_ellipsis()
                                        .whitespace_nowrap()
                                        .child(ln)
                                })),
                        )
                    })
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .child(
                                studio_btn_icon(
                                    "mt-copy-prompt",
                                    IconName::FileText,
                                    format!(
                                        "Copy Prompt + Lines {}–{}",
                                        range_start + 1,
                                        range_end.max(range_start + 1)
                                    ),
                                    PillVariant::Primary,
                                    total == 0,
                                    p,
                                )
                                .on_click(cx.listener(|this, _, window, cx| {
                                    this.copy_manual_translate_prompt(window, cx);
                                })),
                            )
                            .child(
                                studio_btn_icon(
                                    "mt-export-srt",
                                    IconName::Download,
                                    "Export Source .SRT",
                                    PillVariant::Default,
                                    total == 0 || self.translated_json_path.is_empty(),
                                    p,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.export_subtitles_now("srt", cx);
                                })),
                            ),
                    ),
            )
            .child(div().h(px(1.0)).bg(p.border))
            // Step 2: Paste reply back or import translated SRT
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(7.0))
                    .child(
                        div()
                            .text_size(px(11.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(p.text_dim)
                            .child("STEP 2 · APPLY TRANSLATED KHMER BACK TO SCRIPT"),
                    )
                    .child(
                        div()
                            .text_size(px(11.5))
                            .text_color(p.text_muted)
                            .child("Copy the Khmer reply from your browser (numbered [1] ..., .SRT, or JSON) and click Paste & Apply. All timestamps, speakers, and voice profiles stay intact."),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .child(
                                studio_btn_icon(
                                    "mt-paste-apply",
                                    IconName::Check,
                                    "Paste & Apply from Clipboard",
                                    PillVariant::Primary,
                                    total == 0,
                                    p,
                                )
                                .on_click(cx.listener(|this, _, window, cx| {
                                    this.apply_manual_translation_from_clipboard(window, cx);
                                })),
                            )
                            .child(
                                studio_btn_icon(
                                    "mt-import-srt",
                                    IconName::Upload,
                                    "Import Translated .SRT",
                                    PillVariant::Default,
                                    total == 0 || self.importing_subs,
                                    p,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.show_manual_translate_modal = false;
                                    this.pick_import_subtitle(cx);
                                })),
                            ),
                    ),
            );

        modal_shell(
            "manual-translate-modal",
            560.0,
            "Manual Translate (Browser)",
            p,
            cx.listener(|this, _, _, cx| {
                this.show_manual_translate_modal = false;
                cx.notify();
            }),
            body,
        )
        .into_any_element()
    }

    fn render_glossary_modal(&self, p: &StudioPalette, cx: &mut Context<Self>) -> AnyElement {
        let valid_count = self.glossary_map().len();

        let mut list = div()
            .id("glossary-scroll")
            .max_h(px(240.0))
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap(px(6.0));

        if self.glossary_entries.is_empty() {
            list = list.child(
                div()
                    .py(px(18.0))
                    .text_center()
                    .text_size(px(12.0))
                    .text_color(p.text_dim)
                    .child("No glossary terms yet (e.g. Xiao Ming → សៀវមីង)"),
            );
        } else {
            for entry in &self.glossary_entries {
                let del_id = entry.id.clone();
                list = list.child(
                    div()
                        .px(px(10.0))
                        .py(px(6.0))
                        .rounded(px(6.0))
                        .bg(p.bg_elevated)
                        .border_1()
                        .border_color(p.border)
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(8.0))
                        .child(
                            div()
                                .flex_1()
                                .flex()
                                .items_center()
                                .gap(px(8.0))
                                .text_size(px(12.5))
                                .child(entry.source.clone())
                                .child(div().text_color(p.text_dim).child("→"))
                                .child(div().font_weight(FontWeight::MEDIUM).text_color(p.primary).child(entry.target.clone())),
                        )
                        .child(
                            studio_icon_btn(
                                SharedString::from(format!("gl-del-{}", entry.id)),
                                "✕",
                                PillVariant::DangerGhost,
                                false,
                                p,
                            )
                            .h(px(22.0))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.glossary_entries.retain(|e| e.id != del_id);
                                this.storage.save_glossary(&this.glossary_entries);
                                cx.notify();
                            })),
                        ),
                );
            }
        }

        modal_shell(
            "glossary-modal",
            580.0,
            &format!("Khmer Translation Glossary ({valid_count} active)"),
            p,
            cx.listener(|this, _, _, cx| {
                this.show_glossary_modal = false;
                cx.notify();
            }),
            div()
                .flex()
                .flex_col()
                .gap(px(10.0))
                .child(
                    div()
                        .text_size(px(12.0))
                        .text_color(p.text_muted)
                        .child("Lock character names, titles, or recurring phrases so every episode uses consistent Khmer wording."),
                )
                // Add new term row
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .child(div().flex_1().child(Input::new(&self.glossary_src_input).xsmall()))
                        .child(div().text_color(p.text_dim).child("→"))
                        .child(div().flex_1().child(Input::new(&self.glossary_dst_input).xsmall()))
                        .child(
                            studio_btn("gl-add", "+ Add", PillVariant::Primary, false, p).on_click(
                                cx.listener(|this, _, window, cx| {
                                    let src = this.glossary_src_input.read(cx).value().trim().to_string();
                                    let dst = this.glossary_dst_input.read(cx).value().trim().to_string();
                                    if src.is_empty() || dst.is_empty() {
                                        return;
                                    }
                                    this.glossary_entries.push(GlossaryEntry {
                                        id: format!("g-{}", chrono::Utc::now().timestamp_millis()),
                                        source: src,
                                        target: dst,
                                    });
                                    this.storage.save_glossary(&this.glossary_entries);
                                    this.glossary_src_input
                                        .update(cx, |i, cx| i.set_value("", window, cx));
                                    this.glossary_dst_input
                                        .update(cx, |i, cx| i.set_value("", window, cx));
                                    cx.notify();
                                }),
                            ),
                        ),
                )
                .child(list)
                .child(
                    div()
                        .pt(px(6.0))
                        .border_t_1()
                        .border_color(p.border)
                        .flex()
                        .justify_between()
                        .child(
                            studio_btn(
                                "gl-apply",
                                "Apply to Current Lines",
                                PillVariant::Default,
                                self.segments.is_empty() || valid_count == 0,
                                p,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.apply_glossary_to_current(cx);
                            })),
                        )
                        .child(
                            studio_btn("gl-done", "Done", PillVariant::Primary, false, p)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.show_glossary_modal = false;
                                    cx.notify();
                                })),
                        ),
                ),
        )
        .into_any_element()
    }

    fn render_settings_modal(
        &self,
        p: &StudioPalette,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let tabs = [
            (SettingsTab::General, "Studio & Defaults"),
            (SettingsTab::Paths, "Project & Paths"),
            (SettingsTab::Asr, "Cloud ASR"),
            (SettingsTab::Llm, "AI LLM"),
            (SettingsTab::Runtime, "Runtime & Updates"),
        ];

        let mut tab_bar = div()
            .flex()
            .items_center()
            .gap(px(4.0))
            .pb(px(8.0))
            .border_b_1()
            .border_color(p.border);
        for (tab, lbl) in tabs {
            let active = self.settings_tab == tab;
            tab_bar = tab_bar.child(
                studio_btn(
                    SharedString::from(format!("stab-{lbl}")),
                    lbl,
                    if active { PillVariant::PrimaryGhost } else { PillVariant::Subtle },
                    false,
                    p,
                )
                .on_click(cx.listener(move |this, _, window, cx| {
                    this.settings_tab = tab;
                    if tab == SettingsTab::Asr {
                        this.sync_cloud_asr_inputs(window, cx);
                    } else if tab == SettingsTab::Llm {
                        this.sync_llm_inputs(window, cx);
                    }
                    cx.notify();
                })),
            );
        }

        let body: AnyElement = match self.settings_tab {
            SettingsTab::General => div()
                .flex()
                .flex_col()
                .gap(px(10.0))
                .child(
                    studio_card(p)
                        .flex()
                        .flex_col()
                        .gap(px(8.0))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(div().text_size(px(12.5)).font_weight(FontWeight::SEMIBOLD).child("Appearance"))
                                .child(
                                    studio_btn(
                                        "set-theme-btn",
                                        if self.theme == ThemeMode::Dark {
                                            "Dark Mode (Switch to Light)"
                                        } else {
                                            "Light Mode (Switch to Dark)"
                                        },
                                        PillVariant::Default,
                                        false,
                                        p,
                                    )
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.toggle_theme(window, cx);
                                    })),
                                ),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(div().text_size(px(12.0)).child("Live Subtitle Overlay on Video Monitor"))
                                .child(
                                    studio_toggle("set-sub-ov", self.show_subtitle_overlay, false, p).on_click(
                                        cx.listener(|this, _, _, cx| {
                                            this.show_subtitle_overlay = !this.show_subtitle_overlay;
                                            cx.notify();
                                        }),
                                    ),
                                ),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(div().text_size(px(12.0)).child("Compact Script Mode (Collapse Timeline)"))
                                .child(
                                    studio_toggle("set-dock-col", self.dock_collapsed, false, p).on_click(
                                        cx.listener(|this, _, _, cx| {
                                            this.dock_collapsed = !this.dock_collapsed;
                                            cx.notify();
                                        }),
                                    ),
                                ),
                        ),
                )
                .child(
                    studio_card(p)
                        .flex()
                        .flex_col()
                        .gap(px(8.0))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(div().text_size(px(12.5)).font_weight(FontWeight::SEMIBOLD).child("Pipeline Defaults"))
                                .child(
                                    div()
                                        .flex()
                                        .gap(px(6.0))
                                        .child(
                                            studio_btn("set-save-def", "Save Current as Default", PillVariant::PrimaryGhost, self.running, p)
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.save_studio_defaults(cx);
                                                })),
                                        )
                                        .child(
                                            studio_btn("set-rst-def", "Reset Factory Defaults", PillVariant::Default, self.running, p)
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.reset_studio_defaults(cx);
                                                })),
                                        ),
                                ),
                        )
                        .child(
                            div()
                                .text_size(px(11.5))
                                .text_color(p.text_muted)
                                .child(format!(
                                    "Active: {} ({}) · {} → km · {} · {} · Voice: {}",
                                    self.asr_backend.label(),
                                    self.asr_model,
                                    self.source_lang,
                                    self.translate_backend,
                                    self.tts_backend,
                                    voice_label(&self.tts_voice)
                                )),
                        ),
                )
                .into_any_element(),

            SettingsTab::Paths => div()
                .flex()
                .flex_col()
                .gap(px(8.0))
                .child(path_row(
                    "Input Video",
                    &self.video_path,
                    "path-pick-vid",
                    "Browse",
                    p,
                    cx.listener(|this, _, _, cx| this.pick_video(cx)),
                ))
                .child(path_row(
                    "Output MP4 Path",
                    &self.output_path,
                    "path-pick-out",
                    "Browse",
                    p,
                    cx.listener(|this, _, _, cx| this.pick_output_path(cx)),
                ))
                .child(path_row(
                    "Translated JSON",
                    &self.translated_json_path,
                    "path-pick-json",
                    "Load JSON",
                    p,
                    cx.listener(|this, _, _, cx| this.pick_translated_json(cx)),
                ))
                .child(
                    div()
                        .pt(px(8.0))
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_size(px(11.5))
                                .text_color(p.text_dim)
                                .child(format!(
                                    "{} recent projects · {} glossary terms",
                                    self.recent_sessions.len(),
                                    self.glossary_entries.len()
                                )),
                        )
                        .child(
                            div()
                                .flex()
                                .gap(px(6.0))
                                .child(
                                    studio_btn("path-clr-rec", "Clear Recent", PillVariant::Default, self.recent_sessions.is_empty(), p)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.recent_sessions.clear();
                                            this.storage.save_recent_sessions(&[]);
                                            cx.notify();
                                        })),
                                )
                                .child(
                                    studio_btn("path-clr-sess", "New Workspace", PillVariant::DangerGhost, self.running, p)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.clear_session(cx);
                                        })),
                                ),
                        ),
                )
                .into_any_element(),

            SettingsTab::Asr => {
                let active_cloud = self.active_cloud_asr_backend();
                let mut prov_row = div().flex().gap(px(6.0));
                for b in [AsrBackend::Groq, AsrBackend::Openai, AsrBackend::Gemini] {
                    prov_row = prov_row.child(
                        studio_btn(
                            SharedString::from(format!("casr-{}", b.as_str())),
                            b.label(),
                            if active_cloud == b { PillVariant::PrimaryGhost } else { PillVariant::Default },
                            false,
                            p,
                        )
                        .on_click(cx.listener(move |this, _, window, cx| {
                            this.asr_backend = b;
                            this.sync_cloud_asr_inputs(window, cx);
                            cx.notify();
                        })),
                    );
                }
                div()
                    .flex()
                    .flex_col()
                    .gap(px(10.0))
                    .child(prov_row)
                    .child(field_input("Model Name", &self.asr_model_input, p))
                    .child(field_input("Base URL", &self.asr_url_input, p))
                    .child(field_input("API Key (stored locally in config dir)", &self.asr_key_input, p))
                    .into_any_element()
            }

            SettingsTab::Llm => {
                let mut entries = self.llm_config.providers.clone();
                if entries.is_empty() {
                    let mut tmp = self.llm_config.clone();
                    tmp.ensure_providers();
                    entries = tmp.providers;
                }

                let configured_cnt = entries
                    .iter()
                    .filter(|e| e.enabled && e.is_configured())
                    .count();
                let any_testing = self
                    .llm_health
                    .values()
                    .any(|s| matches!(s, LlmHealthState::Testing));

                let mut provider_list = div().flex().flex_col().gap(px(6.0));
                let entry_count = entries.len();
                for (pos, entry) in entries.iter().enumerate() {
                    let prov = entry.provider;
                    let is_selected = self.llm_config.provider == prov;
                    let is_configured = entry.is_configured();
                    let health = self
                        .llm_health
                        .get(&prov)
                        .cloned()
                        .unwrap_or(LlmHealthState::Idle);
                    let is_testing = matches!(health, LlmHealthState::Testing);

                    let (dot_color, status_text, status_fg) = match &health {
                        LlmHealthState::Testing => (p.primary, "Verifying…".to_string(), p.primary),
                        LlmHealthState::Ready { latency_ms, .. } => (
                            p.success,
                            format!("Ready · {latency_ms} ms"),
                            p.success,
                        ),
                        LlmHealthState::Error(_) => (p.error, "Check failed".to_string(), p.error),
                        LlmHealthState::Idle => {
                            if !entry.enabled {
                                (p.border_bright, "Disabled".to_string(), p.text_dim)
                            } else if is_configured {
                                (p.success, "Configured".to_string(), p.text_muted)
                            } else {
                                (p.warning, "Needs API key".to_string(), p.warning)
                            }
                        }
                    };

                    let role_label = if is_selected {
                        "Primary".to_string()
                    } else if entry.enabled && self.llm_config.failover_enabled {
                        format!("Fallback #{}", pos + 1)
                    } else {
                        "Standby".to_string()
                    };

                    let next_enabled = !entry.enabled;
                    provider_list = provider_list.child(
                        div()
                            .id(SharedString::from(format!("llm-card-{}", prov.as_str())))
                            .cursor_pointer()
                            .rounded(px(StudioTokens::RADIUS_MD))
                            .border_1()
                            .border_color(if is_selected {
                                p.primary_border
                            } else {
                                p.border
                            })
                            .bg(if is_selected {
                                p.bg_elevated
                            } else {
                                p.bg_panel
                            })
                            .when(is_selected, |d| d.border_l_2().border_color(p.primary))
                            .hover(|s| s.bg(p.bg_hover))
                            .p(px(9.0))
                            .flex()
                            .flex_col()
                            .gap(px(6.0))
                            .on_click(cx.listener(move |this, _, window, cx| {
                                this.llm_config.select_provider(prov);
                                this.storage.save_llm_config(&this.llm_config);
                                this.sync_llm_inputs(window, cx);
                                cx.notify();
                            }))
                            // Top row: status dot + name + role tag + enable toggle
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(6.0))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(6.0))
                                            .min_w_0()
                                            .child(
                                                div()
                                                    .size(px(7.0))
                                                    .rounded(px(999.0))
                                                    .bg(dot_color)
                                                    .flex_shrink_0(),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(12.0))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(p.text_main)
                                                    .overflow_hidden()
                                                    .text_ellipsis()
                                                    .whitespace_nowrap()
                                                    .child(prov.label()),
                                            ),
                                    )
                                    .child(
                                        studio_toggle(
                                            SharedString::from(format!("llm-en-{}", prov.as_str())),
                                            entry.enabled,
                                            false,
                                            p,
                                        )
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            cx.stop_propagation();
                                            this.llm_config.set_provider_enabled(prov, next_enabled);
                                            this.storage.save_llm_config(&this.llm_config);
                                            cx.notify();
                                        })),
                                    ),
                            )
                            // Meta row: model + live status
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(6.0))
                                    .child(
                                        div()
                                            .font_family(MONO_FONT_FAMILY)
                                            .text_size(px(10.5))
                                            .text_color(p.text_dim)
                                            .overflow_hidden()
                                            .text_ellipsis()
                                            .whitespace_nowrap()
                                            .child(entry.model.clone()),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(status_fg)
                                            .whitespace_nowrap()
                                            .child(status_text),
                                    ),
                            )
                            // Footer row: Role badge + Verify + Priority Up/Down
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .pt(px(2.0))
                                    .border_t_1()
                                    .border_color(p.border)
                                    .child(
                                        div()
                                            .text_size(px(10.0))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(if is_selected {
                                                p.primary
                                            } else {
                                                p.text_dim
                                            })
                                            .child(role_label),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(2.0))
                                            .child(
                                                studio_btn_icon(
                                                    SharedString::from(format!(
                                                        "llm-ver-{}",
                                                        prov.as_str()
                                                    )),
                                                    if is_testing {
                                                        IconName::LoaderCircle
                                                    } else {
                                                        IconName::RefreshCw
                                                    },
                                                    "Verify",
                                                    PillVariant::Subtle,
                                                    is_testing,
                                                    p,
                                                )
                                                .h(px(21.0))
                                                .px(px(6.0))
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    cx.stop_propagation();
                                                    this.verify_llm_provider(prov, cx);
                                                })),
                                            )
                                            .child(
                                                studio_icon_btn_svg(
                                                    SharedString::from(format!(
                                                        "llm-up-{}",
                                                        prov.as_str()
                                                    )),
                                                    IconName::ChevronUp,
                                                    PillVariant::Subtle,
                                                    pos == 0,
                                                    p,
                                                )
                                                .h(px(21.0))
                                                .min_w(px(21.0))
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    cx.stop_propagation();
                                                    this.llm_config.move_provider(prov, -1);
                                                    this.storage.save_llm_config(&this.llm_config);
                                                    cx.notify();
                                                })),
                                            )
                                            .child(
                                                studio_icon_btn_svg(
                                                    SharedString::from(format!(
                                                        "llm-dn-{}",
                                                        prov.as_str()
                                                    )),
                                                    IconName::ChevronDown,
                                                    PillVariant::Subtle,
                                                    pos + 1 >= entry_count,
                                                    p,
                                                )
                                                .h(px(21.0))
                                                .min_w(px(21.0))
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    cx.stop_propagation();
                                                    this.llm_config.move_provider(prov, 1);
                                                    this.storage.save_llm_config(&this.llm_config);
                                                    cx.notify();
                                                })),
                                            ),
                                    ),
                            ),
                    );
                }

                let active_prov = self.llm_config.provider;
                let active_health = self
                    .llm_health
                    .get(&active_prov)
                    .cloned()
                    .unwrap_or(LlmHealthState::Idle);
                let active_testing = matches!(active_health, LlmHealthState::Testing);

                let mut tone_row = div().flex().flex_wrap().gap(px(4.0));
                for t in LlmTone::ALL {
                    let short = match t {
                        LlmTone::Conversational => "Conversational",
                        LlmTone::Casual => "Casual / Vlog",
                        LlmTone::Formal => "Formal",
                        LlmTone::Concise => "Concise Dub",
                    };
                    tone_row = tone_row.child(
                        studio_btn(
                            SharedString::from(format!("llmt-{}", t.as_str())),
                            short,
                            if self.llm_config.tone == t {
                                PillVariant::PrimaryGhost
                            } else {
                                PillVariant::Default
                            },
                            false,
                            p,
                        )
                        .h(px(23.0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.llm_config.tone = t;
                            this.storage.save_llm_config(&this.llm_config);
                            cx.notify();
                        })),
                    );
                }

                let mut batch_seg = div()
                    .w_full()
                    .p(px(2.0))
                    .rounded(px(StudioTokens::RADIUS_MD))
                    .bg(p.bg_segmented)
                    .border_1()
                    .border_color(p.border)
                    .grid()
                    .grid_cols(3)
                    .gap(px(2.0));
                for (sz, lbl) in [(12u32, "12 · Safe"), (35, "35 · Balanced"), (50, "50 · Max")] {
                    batch_seg = batch_seg.child(
                        studio_segment_item(
                            SharedString::from(format!("llmb-{sz}")),
                            lbl,
                            self.llm_config.batch_size == sz,
                            false,
                            p,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.llm_config.batch_size = sz;
                            this.storage.save_llm_config(&this.llm_config);
                            cx.notify();
                        })),
                    );
                }

                let mut pace_seg = div()
                    .w_full()
                    .p(px(2.0))
                    .rounded(px(StudioTokens::RADIUS_MD))
                    .bg(p.bg_segmented)
                    .border_1()
                    .border_color(p.border)
                    .grid()
                    .grid_cols(3)
                    .gap(px(2.0));
                for (sec, lbl) in [(0.0_f64, "Off · Paid"), (4.5, "4.5s · Free"), (8.0, "8s · Strict")] {
                    let active = (self.llm_config.min_request_interval_sec - sec).abs() < 0.25;
                    pace_seg = pace_seg.child(
                        studio_segment_item(
                            SharedString::from(format!("llmp-{lbl}")),
                            lbl,
                            active,
                            false,
                            p,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.llm_config.min_request_interval_sec = sec;
                            this.storage.save_llm_config(&this.llm_config);
                            cx.notify();
                        })),
                    );
                }

                let quota_hint = if !self.segments.is_empty() {
                    let est_reqs = (self.segments.len() as u32)
                        .div_ceil(self.llm_config.batch_size.max(1));
                    format!(
                        "~{est_reqs} API request{} for {} lines · persistent disk cache & smart pause splitting active.",
                        if est_reqs == 1 { "" } else { "s" },
                        self.segments.len()
                    )
                } else {
                    "Persistent disk cache & smart pause splitting active — completed lines are reused on retry.".to_string()
                };

                let url_hint = match active_prov {
                    LlmProvider::Gemini => "Base URL (Google Gemini REST API)",
                    LlmProvider::Openai => "Base URL (OpenAI, OpenRouter, Groq, DeepSeek, LiteLLM)",
                    LlmProvider::Ollama => "Base URL (Local Ollama server)",
                };
                let key_hint = match active_prov {
                    LlmProvider::Gemini => {
                        "API Key (comma-separated for multi-key rotation · also powers Gemini TTS)"
                    }
                    LlmProvider::Openai => "API Key (stored locally)",
                    LlmProvider::Ollama => "API Key (optional for local Ollama)",
                };

                div()
                    .flex()
                    .flex_col()
                    .gap(px(10.0))
                    // Top Adobe Telemetry & Action Bar
                    .child(
                        div()
                            .px(px(10.0))
                            .py(px(7.0))
                            .rounded(px(StudioTokens::RADIUS_MD))
                            .bg(p.bg_elevated)
                            .border_1()
                            .border_color(p.border)
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(10.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(10.0))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(6.0))
                                            .child(
                                                div()
                                                    .size(px(7.0))
                                                    .rounded(px(999.0))
                                                    .bg(if configured_cnt > 0 {
                                                        p.success
                                                    } else {
                                                        p.warning
                                                    }),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(11.5))
                                                    .font_weight(FontWeight::MEDIUM)
                                                    .text_color(p.text_main)
                                                    .child(format!(
                                                        "{configured_cnt}/{} providers configured",
                                                        entries.len()
                                                    )),
                                            ),
                                    )
                                    .child(div().w(px(1.0)).h(px(13.0)).bg(p.border))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(7.0))
                                            .child(
                                                div()
                                                    .text_size(px(11.5))
                                                    .text_color(p.text_muted)
                                                    .child("Auto-Failover"),
                                            )
                                            .child(
                                                studio_toggle(
                                                    "llm-failover-tog",
                                                    self.llm_config.failover_enabled,
                                                    false,
                                                    p,
                                                )
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.llm_config.failover_enabled =
                                                        !this.llm_config.failover_enabled;
                                                    this.storage.save_llm_config(&this.llm_config);
                                                    cx.notify();
                                                })),
                                            ),
                                    ),
                            )
                            .child(
                                studio_btn_icon(
                                    "llm-verify-all",
                                    if any_testing {
                                        IconName::LoaderCircle
                                    } else {
                                        IconName::RefreshCw
                                    },
                                    if any_testing {
                                        "Verifying…"
                                    } else {
                                        "Verify All"
                                    },
                                    PillVariant::Default,
                                    any_testing,
                                    p,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.verify_all_llm_providers(cx);
                                })),
                            ),
                    )
                    // 2-Column Adobe Pro Provider Console
                    .child(
                        div()
                            .flex()
                            .items_start()
                            .gap(px(12.0))
                            // Left: Ordered Provider Chain
                            .child(
                                div()
                                    .w(px(262.0))
                                    .flex_shrink_0()
                                    .flex()
                                    .flex_col()
                                    .gap(px(6.0))
                                    .child(
                                        div()
                                            .text_size(px(10.0))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(p.text_dim)
                                            .child("PROVIDER CHAIN (FAILOVER ORDER)"),
                                    )
                                    .child(provider_list),
                            )
                            // Right: Selected Provider Editor + Quota Saver
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .p(px(11.0))
                                    .rounded(px(StudioTokens::RADIUS_MD))
                                    .bg(p.bg_elevated)
                                    .border_1()
                                    .border_color(p.border)
                                    .flex()
                                    .flex_col()
                                    .gap(px(9.0))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .justify_between()
                                            .gap(px(8.0))
                                            .child(
                                                div()
                                                    .text_size(px(12.5))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(p.text_main)
                                                    .child(active_prov.label()),
                                            )
                                            .child(
                                                studio_btn_icon(
                                                    "llm-test-active",
                                                    if active_testing {
                                                        IconName::LoaderCircle
                                                    } else {
                                                        IconName::Play
                                                    },
                                                    if active_testing {
                                                        "Testing…"
                                                    } else {
                                                        "Send Test"
                                                    },
                                                    PillVariant::PrimaryGhost,
                                                    active_testing,
                                                    p,
                                                )
                                                .h(px(23.0))
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.verify_llm_provider(active_prov, cx);
                                                })),
                                            ),
                                    )
                                    .when_some(
                                        match &active_health {
                                            LlmHealthState::Ready { latency_ms, sample } => Some((
                                                true,
                                                format!(
                                                    "Connected in {latency_ms} ms{}",
                                                    if sample.is_empty() {
                                                        String::new()
                                                    } else {
                                                        format!(" · sample: {sample}")
                                                    }
                                                ),
                                            )),
                                            LlmHealthState::Error(msg) => Some((false, msg.clone())),
                                            _ => None,
                                        },
                                        |d, (ok, msg)| {
                                            d.child(
                                                div()
                                                    .px(px(8.0))
                                                    .py(px(5.0))
                                                    .rounded(px(StudioTokens::RADIUS_SM))
                                                    .border_1()
                                                    .border_color(if ok {
                                                        p.success_border
                                                    } else {
                                                        p.error_border
                                                    })
                                                    .bg(if ok { p.success_bg } else { p.error_bg })
                                                    .text_size(px(11.0))
                                                    .text_color(if ok { p.success } else { p.error })
                                                    .child(msg),
                                            )
                                        },
                                    )
                                    .child(field_input("Model", &self.llm_model_input, p))
                                    .child(field_input(url_hint, &self.llm_url_input, p))
                                    .child(field_input(key_hint, &self.llm_key_input, p))
                                    .child(
                                        div()
                                            .flex()
                                            .flex_col()
                                            .gap(px(4.0))
                                            .child(
                                                div()
                                                    .text_size(px(11.0))
                                                    .text_color(p.text_muted)
                                                    .child("Khmer Dubbing Tone"),
                                            )
                                            .child(tone_row),
                                    )
                                    .child(
                                        div()
                                            .pt(px(7.0))
                                            .border_t_1()
                                            .border_color(p.border)
                                            .flex()
                                            .flex_col()
                                            .gap(px(7.0))
                                            .child(
                                                div()
                                                    .flex()
                                                    .flex_col()
                                                    .gap(px(4.0))
                                                    .child(
                                                        div()
                                                            .text_size(px(11.0))
                                                            .text_color(p.text_muted)
                                                            .child("Lines per Request (Quota Saver)"),
                                                    )
                                                    .child(batch_seg),
                                            )
                                            .child(
                                                div()
                                                    .flex()
                                                    .flex_col()
                                                    .gap(px(4.0))
                                                    .child(
                                                        div()
                                                            .text_size(px(11.0))
                                                            .text_color(p.text_muted)
                                                            .child("Request Pacing (RPM Guard)"),
                                                    )
                                                    .child(pace_seg),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(10.5))
                                                    .text_color(p.text_dim)
                                                    .child(quota_hint),
                                            ),
                                    ),
                            ),
                    )
                    .into_any_element()
            }

            SettingsTab::Runtime => {
                let env = self.env_status.as_ref();
                let missing_core = env
                    .map(|e| !e.pipeline_ok || !e.python_ok || !e.ffmpeg_ok || !e.ffprobe_ok)
                    .unwrap_or(true);
                let env_summary = env
                    .map(|e| e.setup_hint.clone())
                    .unwrap_or_else(|| "Checking local Python, AI packages, and FFmpeg…".into());
                let upd = self.update_info.as_ref();
                let has_update = upd.is_some_and(|u| u.update_available);
                let latest_ver = upd.map(|u| u.latest_version.clone()).unwrap_or_default();

                div()
                    .flex()
                    .flex_col()
                    .gap(px(10.0))
                    // Card 1: Application version & update status
                    .child(
                        studio_card(p)
                            .p(px(12.0))
                            .flex()
                            .flex_col()
                            .gap(px(10.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(10.0))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(10.0))
                                            .child(
                                                div()
                                                    .size(px(34.0))
                                                    .rounded(px(8.0))
                                                    .bg(p.primary_bg)
                                                    .border_1()
                                                    .border_color(p.primary_border)
                                                    .flex()
                                                    .items_center()
                                                    .justify_center()
                                                    .child(
                                                        studio_svg(IconName::Sparkles, 16.0)
                                                            .text_color(p.primary),
                                                    ),
                                            )
                                            .child(
                                                div()
                                                    .flex()
                                                    .flex_col()
                                                    .gap(px(1.5))
                                                    .child(
                                                        div()
                                                            .text_size(px(13.0))
                                                            .font_weight(FontWeight::SEMIBOLD)
                                                            .text_color(p.text_main)
                                                            .child("Khmer Dub Studio"),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_size(px(11.0))
                                                            .text_color(p.text_muted)
                                                            .child(if self.update_ready_exe.is_some() {
                                                                format!("v{latest_ver} installed — ready to restart")
                                                            } else if self.installing_update {
                                                                let pct = self
                                                                    .update_progress
                                                                    .as_ref()
                                                                    .map(|pr| pr.percent.round() as u32)
                                                                    .unwrap_or(0);
                                                                format!("Downloading update v{latest_ver} ({pct}%)…")
                                                            } else if has_update {
                                                                format!("New release v{latest_ver} is ready to download")
                                                            } else if upd.is_some() {
                                                                "You are running the latest version".to_string()
                                                            } else {
                                                                "Native GPUI desktop studio".to_string()
                                                            }),
                                                    ),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(6.0))
                                            .child(studio_tag(
                                                format!("v{}", env!("CARGO_PKG_VERSION")),
                                                p.text_main,
                                                p.bg_segmented,
                                                p.border,
                                            ))
                                            .when(has_update, |d| {
                                                d.child(studio_tag(
                                                    format!("v{latest_ver} available"),
                                                    p.primary,
                                                    p.primary_bg,
                                                    p.primary_border,
                                                ))
                                            })
                                            .when(upd.is_some() && !has_update, |d| {
                                                d.child(studio_tag(
                                                    "Up to date",
                                                    p.success,
                                                    p.success_bg,
                                                    p.success_border,
                                                ))
                                            }),
                                    ),
                            )
                            .child(
                                div()
                                    .pt(px(8.0))
                                    .border_t_1()
                                    .border_color(p.border)
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(8.0))
                                    .child(
                                        studio_btn_icon(
                                            "rt-updates",
                                            if self.checking_update {
                                                IconName::LoaderCircle
                                            } else {
                                                IconName::RefreshCw
                                            },
                                            if self.checking_update {
                                                "Checking GitHub Releases…"
                                            } else {
                                                "Check for Updates"
                                            },
                                            PillVariant::Default,
                                            self.checking_update || self.installing_update,
                                            p,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.check_updates(cx);
                                        })),
                                    )
                                    .when(has_update, |d| {
                                        d.child(
                                            studio_btn_icon(
                                                "rt-open-update",
                                                if self.update_ready_exe.is_some() {
                                                    IconName::RefreshCw
                                                } else if self.installing_update {
                                                    IconName::LoaderCircle
                                                } else {
                                                    IconName::Download
                                                },
                                                if self.update_ready_exe.is_some() {
                                                    format!("Restart to v{latest_ver}")
                                                } else if self.installing_update {
                                                    "View Download Progress".into()
                                                } else {
                                                    format!("Download v{latest_ver}")
                                                },
                                                PillVariant::Primary,
                                                false,
                                                p,
                                            )
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.show_settings_modal = false;
                                                this.show_update_modal = true;
                                                cx.notify();
                                            })),
                                        )
                                    }),
                            ),
                    )
                    // Card 2: Local AI runtime & dependency downloads
                    .child(
                        studio_card(p)
                            .p(px(12.0))
                            .flex()
                            .flex_col()
                            .gap(px(10.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(8.0))
                                            .child(
                                                div()
                                                    .text_size(px(12.5))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(p.text_main)
                                                    .child("Local AI Runtime & FFmpeg"),
                                            )
                                            .when_some(env, |d, e| {
                                                d.child(studio_tag(
                                                    e.runtime_mode.clone(),
                                                    p.text_muted,
                                                    p.bg_segmented,
                                                    p.border,
                                                ))
                                            }),
                                    )
                                    .child(if self.setup_installing.is_some() {
                                        studio_tag("Downloading…", p.primary, p.primary_bg, p.primary_border)
                                    } else if missing_core {
                                        studio_tag("Setup Needed", p.warning, p.warning_bg, p.warning_border)
                                    } else {
                                        studio_tag("Ready", p.success, p.success_bg, p.success_border)
                                    }),
                            )
                            .when_some(env, |d, e| {
                                d.child(
                                    div()
                                        .flex()
                                        .flex_wrap()
                                        .gap(px(6.0))
                                        .child(status_chip(
                                            "Python",
                                            if e.python_ok { "Ready" } else { "Missing" },
                                            e.python_ok,
                                            p,
                                        ))
                                        .child(status_chip(
                                            "FFmpeg",
                                            if e.ffmpeg_ok && e.ffprobe_ok { "Ready" } else { "Missing" },
                                            e.ffmpeg_ok && e.ffprobe_ok,
                                            p,
                                        ))
                                        .child(status_chip(
                                            "Compute",
                                            if e.cuda_ok {
                                                "CUDA GPU"
                                            } else if !e.gpu_name.is_empty() {
                                                "CPU (GPU found)"
                                            } else {
                                                "CPU"
                                            },
                                            true,
                                            p,
                                        )),
                                )
                            })
                            .child(
                                div()
                                    .text_size(px(11.5))
                                    .text_color(p.text_muted)
                                    .child(env_summary),
                            )
                            .child(
                                div()
                                    .pt(px(8.0))
                                    .border_t_1()
                                    .border_color(p.border)
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(8.0))
                                    .child(
                                        studio_btn_icon(
                                            "rt-recheck",
                                            if self.setup_checking {
                                                IconName::LoaderCircle
                                            } else {
                                                IconName::RefreshCw
                                            },
                                            if self.setup_checking { "Checking…" } else { "Re-check" },
                                            PillVariant::Default,
                                            self.setup_checking || self.setup_installing.is_some(),
                                            p,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.recheck_environment(cx);
                                        })),
                                    )
                                    .child(
                                        studio_btn_icon(
                                            "rt-wizard",
                                            if self.setup_installing.is_some() {
                                                IconName::LoaderCircle
                                            } else {
                                                IconName::Download
                                            },
                                            if self.setup_installing.is_some() {
                                                "View Runtime Download…"
                                            } else if missing_core {
                                                "Download & Setup Runtime"
                                            } else {
                                                "Manage Runtime & GPU"
                                            },
                                            if missing_core || self.setup_installing.is_some() {
                                                PillVariant::Primary
                                            } else {
                                                PillVariant::PrimaryGhost
                                            },
                                            false,
                                            p,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.show_settings_modal = false;
                                            this.show_setup_wizard = true;
                                            cx.notify();
                                        })),
                                    ),
                            ),
                    )
                    .into_any_element()
            }
        };

        modal_shell(
            "settings-modal",
            if self.settings_tab == SettingsTab::Llm {
                760.0
            } else {
                660.0
            },
            "Studio Settings & Runtime",
            p,
            cx.listener(|this, _, _, cx| {
                this.show_settings_modal = false;
                cx.notify();
            }),
            div()
                .flex()
                .flex_col()
                .gap(px(12.0))
                .child(tab_bar)
                .child(body),
        )
        .into_any_element()
    }

    fn render_setup_wizard(&self, p: &StudioPalette, cx: &mut Context<Self>) -> AnyElement {
        let installing_mode = self.setup_installing.as_deref();
        let is_installing = installing_mode.is_some();
        let busy = self.setup_checking || is_installing;
        let env = self.env_status.as_ref();
        let missing_core = env
            .map(|e| !e.pipeline_ok || !e.python_ok || !e.ffmpeg_ok || !e.ffprobe_ok)
            .unwrap_or(true);
        let can_install_py = env.is_some_and(|e| {
            e.pipeline_ok
                && (!e.python_ok
                    || !e.ffmpeg_ok
                    || !e.ffprobe_ok
                    || !e.missing_packages.is_empty())
                && e.runtime_mode != "bundled"
        });
        let can_cuda = env.is_some_and(|e| {
            e.pipeline_ok
                && e.python_ok
                && !e.gpu_name.is_empty()
                && !e.cuda_ok
                && e.runtime_mode != "bundled"
        });

        let (hero_bg, hero_border, hero_accent, hero_title, hero_sub, hero_tag) =
            if installing_mode == Some("python") {
                (
                    p.primary_bg,
                    p.primary_border,
                    p.primary,
                    "Downloading Dubbing Runtime…",
                    "One-time automatic setup of Python 3.12, AI engines, and FFmpeg — preserved across future app updates.".to_string(),
                    studio_tag("Downloading", p.primary, p.primary_bg, p.primary_border),
                )
            } else if installing_mode == Some("cuda") {
                (
                    p.primary_bg,
                    p.primary_border,
                    p.primary,
                    "Enabling NVIDIA GPU Acceleration…",
                    "Downloading PyTorch CUDA & ONNX GPU runtime for faster local transcription and vocal separation.".to_string(),
                    studio_tag("GPU Setup", p.primary, p.primary_bg, p.primary_border),
                )
            } else if self.setup_checking {
                (
                    p.bg_elevated,
                    p.border,
                    p.primary,
                    "Inspecting Local Environment…",
                    "Checking Python, Whisper/diarization packages, GPU support, and FFmpeg…".to_string(),
                    studio_tag("Checking", p.text_muted, p.bg_segmented, p.border),
                )
            } else if !self.setup_error.is_empty() {
                (
                    p.error_bg,
                    p.error_border,
                    p.error,
                    "Runtime Download Interrupted",
                    "Review the error below or expand the technical log, then click Retry.".to_string(),
                    studio_tag("Needs Attention", p.error, p.error_bg, p.error_border),
                )
            } else if missing_core {
                (
                    p.warning_bg,
                    p.warning_border,
                    p.warning,
                    "One-Time Runtime Download Needed",
                    env.map(|e| e.setup_hint.clone()).unwrap_or_else(|| {
                        "Click below to automatically download Python 3.12, AI engines, and FFmpeg.".into()
                    }),
                    studio_tag("Setup Needed", p.warning, p.warning_bg, p.warning_border),
                )
            } else {
                (
                    p.success_bg,
                    p.success_border,
                    p.success,
                    "Dubbing Runtime Ready",
                    "All Python AI engines, voice tools, and FFmpeg binaries are installed and verified.".to_string(),
                    studio_tag("Ready", p.success, p.success_bg, p.success_border),
                )
            };

        let mut content = div().flex().flex_col().gap(px(12.0));

        // 1. Hero status header card
        content = content.child(
            div()
                .p(px(12.0))
                .rounded(px(8.0))
                .bg(p.bg_elevated)
                .border_1()
                .border_color(hero_border)
                .flex()
                .items_center()
                .justify_between()
                .gap(px(12.0))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .items_center()
                        .gap(px(12.0))
                        .child(
                            div()
                                .size(px(38.0))
                                .flex_shrink_0()
                                .rounded(px(9.0))
                                .bg(hero_bg)
                                .border_1()
                                .border_color(hero_border)
                                .flex()
                                .items_center()
                                .justify_center()
                                .child(if busy {
                                    studio_spinner("sw-hero-spin", 18.0, hero_accent)
                                } else if !self.setup_error.is_empty() {
                                    studio_svg(IconName::X, 18.0).text_color(hero_accent).into_any_element()
                                } else if missing_core {
                                    studio_svg(IconName::Download, 18.0).text_color(hero_accent).into_any_element()
                                } else {
                                    studio_svg(IconName::CircleCheck, 18.0).text_color(hero_accent).into_any_element()
                                }),
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .flex()
                                .flex_col()
                                .gap(px(2.5))
                                .child(
                                    div()
                                        .text_size(px(13.5))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(p.text_main)
                                        .child(hero_title),
                                )
                                .child(
                                    div()
                                        .text_size(px(11.5))
                                        .text_color(p.text_muted)
                                        .child(hero_sub),
                                ),
                        ),
                )
                .child(hero_tag),
        );

        // 2. Live multi-step download progress card (shown while downloading/installing)
        if is_installing {
            let is_cuda_mode = installing_mode == Some("cuda");
            let (steps, active_idx, pct) = if is_cuda_mode {
                let idx = match self.setup_step.as_str() {
                    "complete" => 2usize,
                    "verify" => 1usize,
                    _ => 0usize,
                };
                let pct = match idx {
                    0 => 0.42f32,
                    1 => 0.82f32,
                    _ => 1.0f32,
                };
                (
                    vec![
                        ("1", "PyTorch CUDA & ONNX GPU"),
                        ("2", "Verify GPU Runtime"),
                    ],
                    idx,
                    pct,
                )
            } else {
                let idx = match self.setup_step.as_str() {
                    "venv" | "pip" => 0usize,
                    "torch" => 1usize,
                    "requirements" => 2usize,
                    "ffmpeg" => 3usize,
                    "complete" => 4usize,
                    _ => 0usize,
                };
                let pct = match idx {
                    0 => 0.18f32,
                    1 => 0.45f32,
                    2 => 0.72f32,
                    3 => 0.90f32,
                    _ => 1.0f32,
                };
                (
                    vec![
                        ("1", "Python 3.12"),
                        ("2", "PyTorch AI"),
                        ("3", "Dubbing Pack"),
                        ("4", "FFmpeg"),
                    ],
                    idx,
                    pct,
                )
            };

            let total_steps = steps.len();
            let display_step = (active_idx + 1).min(total_steps);
            let pct_int = (pct * 100.0).round() as u32;
            let live_line = if self.setup_detail.is_empty() {
                "Working…".to_string()
            } else {
                self.setup_detail.clone()
            };

            content = content.child(
                studio_card(p)
                    .p(px(12.0))
                    .flex()
                    .flex_col()
                    .gap(px(10.0))
                    .child(render_step_track("sw-step", &steps, active_idx, true, p))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(5.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .flex_1()
                                            .min_w_0()
                                            .overflow_hidden()
                                            .text_ellipsis()
                                            .whitespace_nowrap()
                                            .text_size(px(11.5))
                                            .text_color(p.text_main)
                                            .child(live_line),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.0))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(p.primary)
                                            .whitespace_nowrap()
                                            .child(format!("Step {display_step}/{total_steps} · {pct_int}%")),
                                    ),
                            )
                            .child(studio_bar(pct, p.primary, p.bg_segmented, 7.0)),
                    ),
            );
        }

        // 3. Error banner (only on failure)
        if !self.setup_error.is_empty() {
            content = content.child(
                div()
                    .p(px(10.0))
                    .rounded(px(7.0))
                    .bg(p.error_bg)
                    .border_1()
                    .border_color(p.error_border)
                    .text_size(px(11.5))
                    .text_color(p.error)
                    .child(self.setup_error.clone()),
            );
        }

        // 4. Clean 2x2 component status grid
        if let Some(e) = env {
            let py_status = if e.python_ok {
                ("Ready", true)
            } else if installing_mode == Some("python") {
                ("Installing…", false)
            } else if e.python_found {
                ("Needs Packages", false)
            } else {
                ("Not Installed", false)
            };
            let ff_ok = e.ffmpeg_ok && e.ffprobe_ok;
            let ff_status = if ff_ok {
                ("Ready", true)
            } else if installing_mode == Some("python") {
                ("Queued", false)
            } else {
                ("Missing", false)
            };
            let pkg_ok = e.missing_packages.is_empty() && e.python_ok;
            let pkg_label = if pkg_ok {
                "All Installed".to_string()
            } else if e.missing_packages.is_empty() {
                "Pending Python".to_string()
            } else {
                format!("{} missing", e.missing_packages.len())
            };
            let pkg_detail = if e.missing_packages.is_empty() {
                "Whisper, TTS, Diarization, Vocals".to_string()
            } else {
                e.missing_packages.join(", ")
            };
            let (gpu_label, gpu_ok, gpu_detail) = if e.cuda_ok {
                (
                    "CUDA Active".to_string(),
                    true,
                    if e.gpu_name.is_empty() {
                        "GPU acceleration enabled".to_string()
                    } else {
                        e.gpu_name.clone()
                    },
                )
            } else if !e.gpu_name.is_empty() {
                (
                    "CPU Mode".to_string(),
                    true,
                    format!("{} detected (CUDA optional)", e.gpu_name),
                )
            } else {
                (
                    "CPU Mode".to_string(),
                    true,
                    "Runs locally on CPU".to_string(),
                )
            };

            content = content.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .child(
                        div()
                            .flex()
                            .gap(px(6.0))
                            .child(component_status_tile(
                                "Python 3.12 Core",
                                py_status.0,
                                &format!("Mode: {}", e.runtime_mode),
                                py_status.1,
                                p,
                            ))
                            .child(component_status_tile(
                                "FFmpeg & FFprobe",
                                ff_status.0,
                                "Audio extraction & video export",
                                ff_status.1,
                                p,
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .gap(px(6.0))
                            .child(component_status_tile(
                                "AI & Voice Packages",
                                &pkg_label,
                                &pkg_detail,
                                pkg_ok,
                                p,
                            ))
                            .child(component_status_tile(
                                "Compute Device",
                                &gpu_label,
                                &gpu_detail,
                                gpu_ok,
                                p,
                            )),
                    )
                    .when(!e.python_path.is_empty(), |d| {
                        d.child(
                            div()
                                .px(px(4.0))
                                .text_size(px(10.5))
                                .text_color(p.text_dim)
                                .overflow_hidden()
                                .text_ellipsis()
                                .whitespace_nowrap()
                                .child(format!("Runtime path: {}", e.python_path)),
                        )
                    }),
            );
        }

        // 5. Collapsible technical log drawer (clean by default; auto-opened on error)
        if !self.setup_logs.is_empty() {
            let log_count = self.setup_logs.len();
            let expanded = self.setup_show_logs;
            let mut log_box = div()
                .rounded(px(7.0))
                .bg(p.bg_elevated)
                .border_1()
                .border_color(p.border)
                .overflow_hidden()
                .flex()
                .flex_col()
                .child(
                    div()
                        .id("sw-toggle-logs")
                        .px(px(10.0))
                        .py(px(6.0))
                        .cursor_pointer()
                        .hover(|s| s.bg(p.bg_hover))
                        .flex()
                        .items_center()
                        .justify_between()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.setup_show_logs = !this.setup_show_logs;
                            cx.notify();
                        }))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(6.0))
                                .child(
                                    studio_svg(IconName::Terminal, 12.0).text_color(p.text_muted),
                                )
                                .child(
                                    div()
                                        .text_size(px(11.0))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(p.text_muted)
                                        .child(format!("Technical Log ({log_count} lines)")),
                                ),
                        )
                        .child(
                            studio_svg(
                                if expanded {
                                    IconName::ChevronUp
                                } else {
                                    IconName::ChevronDown
                                },
                                12.0,
                            )
                            .text_color(p.text_dim),
                        ),
                );
            if expanded {
                let mut pre = div()
                    .id("setup-logs-scroll")
                    .max_h(px(135.0))
                    .overflow_y_scroll()
                    .p(px(8.0))
                    .border_t_1()
                    .border_color(p.border)
                    .bg(p.bg_root)
                    .font_family(MONO_FONT_FAMILY)
                    .text_size(px(10.5))
                    .text_color(p.text_muted)
                    .flex()
                    .flex_col()
                    .gap(px(2.0));
                for l in self.setup_logs.iter().rev().take(60).rev() {
                    pre = pre.child(l.clone());
                }
                log_box = log_box.child(pre);
            }
            content = content.child(log_box);
        }

        // 6. Clean action footer
        content = content.child(
            div()
                .pt(px(10.0))
                .border_t_1()
                .border_color(p.border)
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.0))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .child(
                            studio_btn_icon(
                                "sw-recheck",
                                IconName::RefreshCw,
                                "Re-check",
                                PillVariant::Default,
                                busy,
                                p,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.recheck_environment(cx);
                            })),
                        )
                        .when(can_cuda, |d| {
                            d.child(
                                studio_btn_icon(
                                    "sw-inst-cuda",
                                    if installing_mode == Some("cuda") {
                                        IconName::LoaderCircle
                                    } else {
                                        IconName::Sparkles
                                    },
                                    if installing_mode == Some("cuda") {
                                        "Installing CUDA…"
                                    } else {
                                        "Enable GPU (CUDA)"
                                    },
                                    PillVariant::PrimaryGhost,
                                    busy,
                                    p,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.install_cuda(cx);
                                })),
                            )
                        }),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .when(can_install_py, |d| {
                            d.child(
                                studio_btn_icon(
                                    "sw-inst-py",
                                    if installing_mode == Some("python") {
                                        IconName::LoaderCircle
                                    } else {
                                        IconName::Download
                                    },
                                    if installing_mode == Some("python") {
                                        "Downloading…"
                                    } else if !self.setup_error.is_empty() {
                                        "Retry Download"
                                    } else {
                                        "Download & Install Runtime"
                                    },
                                    PillVariant::Primary,
                                    busy,
                                    p,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.install_python_deps(cx);
                                })),
                            )
                        })
                        .when(!is_installing, |d| {
                            d.child(
                                studio_btn(
                                    "sw-done",
                                    if missing_core { "Skip for Now" } else { "Done" },
                                    if missing_core || can_install_py {
                                        PillVariant::Subtle
                                    } else {
                                        PillVariant::Primary
                                    },
                                    false,
                                    p,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.show_setup_wizard = false;
                                    cx.notify();
                                })),
                            )
                        }),
                ),
        );

        modal_shell(
            "setup-wizard-modal",
            640.0,
            "Runtime & Dependency Downloads",
            p,
            cx.listener(|this, _, _, cx| {
                if this.setup_installing.is_none() {
                    this.show_setup_wizard = false;
                    cx.notify();
                }
            }),
            content,
        )
        .into_any_element()
    }

    fn render_save_profile_modal(&self, p: &StudioPalette, cx: &mut Context<Self>) -> AnyElement {
        modal_shell(
            "save-cast-modal",
            400.0,
            "Save Voice Cast Profile",
            p,
            cx.listener(|this, _, _, cx| {
                this.show_save_profile_modal = false;
                cx.notify();
            }),
            div()
                .flex()
                .flex_col()
                .gap(px(10.0))
                .child(
                    div()
                        .text_size(px(12.0))
                        .text_color(p.text_muted)
                        .child(format!(
                            "Save the current default voice and {} speaker assignment(s) for reuse.",
                            self.speaker_voices.len()
                        )),
                )
                .child(Input::new(&self.save_profile_input).xsmall())
                .child(
                    div()
                        .flex()
                        .justify_end()
                        .gap(px(6.0))
                        .child(
                            studio_btn("sc-cancel", "Cancel", PillVariant::Default, false, p)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.show_save_profile_modal = false;
                                    cx.notify();
                                })),
                        )
                        .child(
                            studio_btn("sc-save", "Save Cast", PillVariant::Primary, false, p)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    let name = this.save_profile_input.read(cx).value().trim().to_string();
                                    if name.is_empty() {
                                        return;
                                    }
                                    let entry = VoiceCastProfile {
                                        id: format!("cast-{}", chrono::Utc::now().timestamp_millis()),
                                        name: name.clone(),
                                        default_voice: this.tts_voice.clone(),
                                        speaker_voices: this.speaker_voices.clone(),
                                        updated_at: chrono::Utc::now().timestamp_millis(),
                                    };
                                    this.voice_profiles
                                        .retain(|v| !v.name.eq_ignore_ascii_case(&name));
                                    this.voice_profiles.insert(0, entry);
                                    this.storage.save_voice_profiles(&this.voice_profiles);
                                    this.show_save_profile_modal = false;
                                    this.status_label = format!("Saved voice cast \"{name}\"");
                                    cx.notify();
                                })),
                        ),
                ),
        )
        .into_any_element()
    }

    fn render_update_modal(&self, p: &StudioPalette, cx: &mut Context<Self>) -> Option<AnyElement> {
        let info = self.update_info.as_ref()?.clone();
        if !info.update_available {
            return None;
        }
        let ver_skip = info.latest_version.clone();
        let rel_url = info.release_url.clone();
        let can_self_update = !info.download_url.is_empty()
            && (info.asset_name.ends_with(".tar.gz") || info.asset_name.ends_with(".zip"));
        let ready_exe = self.update_ready_exe.clone();
        let installing = self.installing_update;
        let prog = self.update_progress.as_ref();

        let (hero_bg, hero_border, hero_accent, hero_sub) = if ready_exe.is_some() {
            (
                p.success_bg,
                p.success_border,
                p.success,
                format!("v{} is installed and ready — restart now to finish.", info.latest_version),
            )
        } else if installing {
            (
                p.primary_bg,
                p.primary_border,
                p.primary,
                "Updating in-place — your Python runtime, AI models, and settings stay intact.".to_string(),
            )
        } else {
            (
                p.primary_bg,
                p.primary_border,
                p.primary,
                "Your Python runtime, AI models, FFmpeg, and settings stay intact across updates.".to_string(),
            )
        };

        let active_step_idx: usize = if ready_exe.is_some() {
            3
        } else if let Some(pr) = prog {
            match pr.stage.as_str() {
                "download" => 0,
                "extract" => 1,
                "install" => 2,
                "done" => 3,
                _ => 0,
            }
        } else {
            0
        };
        let update_steps = vec![
            ("1", "Download"),
            ("2", "Extract"),
            ("3", "Install"),
            ("4", "Restart"),
        ];

        let mut body = div().flex().flex_col().gap(px(12.0));

        // 1. Hero version transition header card
        body = body.child(
            div()
                .p(px(12.0))
                .rounded(px(8.0))
                .bg(p.bg_elevated)
                .border_1()
                .border_color(hero_border)
                .flex()
                .items_center()
                .justify_between()
                .gap(px(12.0))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .items_center()
                        .gap(px(12.0))
                        .child(
                            div()
                                .size(px(38.0))
                                .flex_shrink_0()
                                .rounded(px(9.0))
                                .bg(hero_bg)
                                .border_1()
                                .border_color(hero_border)
                                .flex()
                                .items_center()
                                .justify_center()
                                .child(if installing {
                                    studio_spinner("upd-hero-spin", 18.0, hero_accent)
                                } else if ready_exe.is_some() {
                                    studio_svg(IconName::CircleCheck, 18.0)
                                        .text_color(hero_accent)
                                        .into_any_element()
                                } else {
                                    studio_svg(IconName::Download, 18.0)
                                        .text_color(hero_accent)
                                        .into_any_element()
                                }),
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .flex()
                                .flex_col()
                                .gap(px(4.0))
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .flex_wrap()
                                        .gap(px(6.0))
                                        .child(
                                            div()
                                                .text_size(px(13.0))
                                                .font_weight(FontWeight::SEMIBOLD)
                                                .text_color(p.text_main)
                                                .child("Khmer Dub Studio"),
                                        )
                                        .child(studio_tag(
                                            format!("v{}", info.current_version),
                                            p.text_muted,
                                            p.bg_segmented,
                                            p.border,
                                        ))
                                        .child(
                                            div()
                                                .text_size(px(11.0))
                                                .text_color(p.text_dim)
                                                .child("→"),
                                        )
                                        .child(studio_tag(
                                            format!("v{}", info.latest_version),
                                            if ready_exe.is_some() { p.success } else { p.primary },
                                            if ready_exe.is_some() { p.success_bg } else { p.primary_bg },
                                            if ready_exe.is_some() { p.success_border } else { p.primary_border },
                                        )),
                                )
                                .child(
                                    div()
                                        .text_size(px(11.5))
                                        .text_color(p.text_muted)
                                        .child(hero_sub),
                                ),
                        ),
                )
                .when(info.asset_size > 0, |d| {
                    d.child(studio_tag(
                        format_update_bytes(info.asset_size),
                        p.text_muted,
                        p.bg_segmented,
                        p.border,
                    ))
                }),
        );

        // 2. Live 4-step download & install progress panel
        if installing || ready_exe.is_some() {
            let pct_val = if ready_exe.is_some() {
                100.0f32
            } else {
                prog.map(|pr| pr.percent.clamp(2.0, 99.0)).unwrap_or(4.0)
            };
            let pct_int = pct_val.round() as u32;
            let stage_msg = if ready_exe.is_some() {
                format!("Update v{} installed cleanly", info.latest_version)
            } else {
                prog.filter(|pr| !pr.message.is_empty())
                    .map(|pr| pr.message.clone())
                    .unwrap_or_else(|| format!("Downloading v{}…", info.latest_version))
            };
            let bytes_label = if let Some(pr) = prog {
                if pr.stage == "download" && pr.downloaded > 0 {
                    let tot = if pr.total > 0 { pr.total } else { info.asset_size };
                    if tot > 0 {
                        format!(
                            "{} / {}",
                            format_update_bytes(pr.downloaded),
                            format_update_bytes(tot)
                        )
                    } else {
                        format!("{} downloaded", format_update_bytes(pr.downloaded))
                    }
                } else if ready_exe.is_some() {
                    "All files verified & updated".to_string()
                } else {
                    info.asset_name.clone()
                }
            } else {
                info.asset_name.clone()
            };
            let speed_label = prog
                .filter(|pr| pr.stage == "download" && pr.speed_bps > 0)
                .map(|pr| format_speed_bps(pr.speed_bps))
                .unwrap_or_default();

            body = body.child(
                studio_card(p)
                    .p(px(12.0))
                    .flex()
                    .flex_col()
                    .gap(px(10.0))
                    .child(render_step_track("upd-step", &update_steps, active_step_idx, installing, p))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(5.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .flex_1()
                                            .min_w_0()
                                            .overflow_hidden()
                                            .text_ellipsis()
                                            .whitespace_nowrap()
                                            .text_size(px(11.5))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(p.text_main)
                                            .child(stage_msg),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(if ready_exe.is_some() {
                                                p.success
                                            } else {
                                                p.primary
                                            })
                                            .child(format!("{pct_int}%")),
                                    ),
                            )
                            .child(studio_bar(
                                pct_val / 100.0,
                                if ready_exe.is_some() { p.success } else { p.primary },
                                p.bg_segmented,
                                7.0,
                            ))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .text_size(px(10.5))
                                    .text_color(p.text_dim)
                                    .child(bytes_label)
                                    .child(speed_label),
                            ),
                    ),
            );
        }

        // 3. Error banner
        if !self.update_error.is_empty() {
            body = body.child(
                div()
                    .p(px(10.0))
                    .rounded(px(7.0))
                    .bg(p.error_bg)
                    .border_1()
                    .border_color(p.error_border)
                    .text_size(px(11.5))
                    .text_color(p.error)
                    .child(self.update_error.clone()),
            );
        }

        // 4. Formatted release notes (shown cleanly before installing)
        if !installing && ready_exe.is_none() && !info.notes.is_empty() {
            let parsed_notes = parse_release_notes_lines(&info.notes);
            if !parsed_notes.is_empty() {
                let mut list = div()
                    .id("update-notes-scroll")
                    .max_h(px(195.0))
                    .overflow_y_scroll()
                    .p(px(10.0))
                    .flex()
                    .flex_col()
                    .gap(px(5.0));
                for item in parsed_notes {
                    match item {
                        ReleaseNoteLine::Heading(h) => {
                            list = list.child(
                                div()
                                    .pt(px(2.0))
                                    .text_size(px(11.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(p.text_main)
                                    .child(h),
                            );
                        }
                        ReleaseNoteLine::Bullet(b) => {
                            list = list.child(
                                div()
                                    .flex()
                                    .items_start()
                                    .gap(px(7.0))
                                    .child(
                                        div()
                                            .mt(px(5.5))
                                            .size(px(4.5))
                                            .flex_shrink_0()
                                            .rounded(px(999.0))
                                            .bg(p.primary),
                                    )
                                    .child(
                                        div()
                                            .flex_1()
                                            .min_w_0()
                                            .text_size(px(11.5))
                                            .text_color(p.text_muted)
                                            .child(b),
                                    ),
                            );
                        }
                        ReleaseNoteLine::Text(t) => {
                            list = list.child(
                                div()
                                    .text_size(px(11.5))
                                    .text_color(p.text_muted)
                                    .child(t),
                            );
                        }
                    }
                }
                body = body.child(
                    div()
                        .rounded(px(7.0))
                        .bg(p.bg_elevated)
                        .border_1()
                        .border_color(p.border)
                        .overflow_hidden()
                        .flex()
                        .flex_col()
                        .child(
                            div()
                                .px(px(10.0))
                                .py(px(6.0))
                                .border_b_1()
                                .border_color(p.border)
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    div()
                                        .text_size(px(11.0))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(p.text_main)
                                        .child(format!("What's New in v{}", info.latest_version)),
                                )
                                .child(
                                    div()
                                        .text_size(px(10.5))
                                        .text_color(p.text_dim)
                                        .child(info.tag_name.clone()),
                                ),
                        )
                        .child(list),
                );
            }
        }

        // 5. Focused, uncluttered footer
        let footer = if installing {
            let pct_int = prog.map(|pr| pr.percent.round() as u32).unwrap_or(0);
            div()
                .pt(px(10.0))
                .border_t_1()
                .border_color(p.border)
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.0))
                .child(
                    div()
                        .text_size(px(11.0))
                        .text_color(p.text_dim)
                        .child("Please keep Khmer Dub Studio open until installation completes…"),
                )
                .child(studio_btn_icon(
                    "upd-busy",
                    IconName::LoaderCircle,
                    format!("Updating {pct_int}%"),
                    PillVariant::Primary,
                    true,
                    p,
                ))
        } else if let Some(exe) = ready_exe {
            div()
                .pt(px(10.0))
                .border_t_1()
                .border_color(p.border)
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.0))
                .child(
                    studio_btn("upd-later", "Restart Later", PillVariant::Subtle, false, p)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.show_update_modal = false;
                            cx.notify();
                        })),
                )
                .child(
                    studio_btn_icon(
                        "upd-restart",
                        IconName::RefreshCw,
                        format!("Restart & Launch v{}", info.latest_version),
                        PillVariant::Primary,
                        false,
                        p,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        match backend::relaunch_application(&exe) {
                            Ok(()) => cx.quit(),
                            Err(e) => {
                                this.update_error = e;
                                cx.notify();
                            }
                        }
                    })),
                )
        } else {
            div()
                .pt(px(10.0))
                .border_t_1()
                .border_color(p.border)
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.0))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(4.0))
                        .child(
                            studio_btn(
                                "upd-skip",
                                format!("Skip v{}", info.latest_version),
                                PillVariant::Subtle,
                                false,
                                p,
                            )
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.skipped_update_version = ver_skip.clone();
                                this.storage.save_skipped_update(&ver_skip);
                                this.show_update_modal = false;
                                cx.notify();
                            })),
                        )
                        .when(!rel_url.is_empty(), |d| {
                            let url = rel_url.clone();
                            d.child(with_tooltip(
                                studio_icon_btn_svg(
                                    "upd-open",
                                    IconName::ExternalLink,
                                    PillVariant::Subtle,
                                    false,
                                    p,
                                )
                                .on_click(cx.listener(move |_, _, _, cx| {
                                    cx.open_url(&url);
                                })),
                                "Open release page on GitHub",
                            ))
                        }),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .child(
                            studio_btn("upd-later", "Later", PillVariant::Default, false, p)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.show_update_modal = false;
                                    cx.notify();
                                })),
                        )
                        .when(can_self_update, |d| {
                            d.child(
                                studio_btn_icon(
                                    "upd-install",
                                    IconName::Download,
                                    if !self.update_error.is_empty() {
                                        "Retry Update"
                                    } else {
                                        "Download & Update"
                                    },
                                    PillVariant::Primary,
                                    false,
                                    p,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.install_update(cx);
                                })),
                            )
                        })
                        .when(!can_self_update, |d| {
                            let url = rel_url.clone();
                            d.child(
                                studio_btn_icon(
                                    "upd-open-primary",
                                    IconName::ExternalLink,
                                    "Open Download Page",
                                    PillVariant::Primary,
                                    url.is_empty(),
                                    p,
                                )
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    cx.open_url(&url);
                                    this.show_update_modal = false;
                                    cx.notify();
                                })),
                            )
                        }),
                )
        };

        body = body.child(footer);

        Some(
            modal_shell(
                "update-modal",
                520.0,
                "Software Update",
                p,
                cx.listener(|this, _, _, cx| {
                    if !this.installing_update {
                        this.show_update_modal = false;
                        cx.notify();
                    }
                }),
                body,
            )
            .into_any_element(),
        )
    }
}

fn popup_card(width: f32, p: &StudioPalette) -> Div {
    div()
        .w(px(width))
        .bg(p.bg_panel)
        .border_1()
        .border_color(p.border_bright)
        .rounded(px(9.0))
        .p(px(5.0))
        .shadow_lg()
        .flex()
        .flex_col()
        .gap(px(1.5))
}

fn menu_header(title: &str, p: &StudioPalette) -> Div {
    div()
        .px(px(8.0))
        .py(px(3.0))
        .text_size(px(10.0))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(p.text_dim)
        .child(title.to_string())
}

fn modal_shell(
    id: &'static str,
    width: f32,
    title: &str,
    p: &StudioPalette,
    on_close: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    body: Div,
) -> Stateful<Div> {
    let on_close = std::rc::Rc::new(on_close);
    let on_close_backdrop = on_close.clone();
    let on_close_btn = on_close.clone();
    div()
        .id(id)
        .absolute()
        .inset_0()
        .bg(neutral_overlay(0.5))
        .flex()
        .items_center()
        .justify_center()
        .on_click(move |ev, window, cx| on_close_backdrop(ev, window, cx))
        .child(
            div()
                .id(SharedString::from(format!("{id}-card")))
                .w(px(width))
                .max_w(px(720.0))
                .bg(p.bg_panel)
                .border_1()
                .border_color(p.border_bright)
                .rounded(px(11.0))
                .shadow_lg()
                .overflow_hidden()
                .flex()
                .flex_col()
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .on_click(|_, _, cx| cx.stop_propagation())
                .child(
                    div()
                        .h(px(44.0))
                        .px(px(16.0))
                        .border_b_1()
                        .border_color(p.border)
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_size(px(13.5))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(p.text_main)
                                .child(title.to_string()),
                        )
                        .child(
                            with_tooltip(
                                studio_icon_btn_svg(
                                    SharedString::from(format!("{id}-x")),
                                    IconName::X,
                                    PillVariant::Subtle,
                                    false,
                                    p,
                                )
                                .on_click(move |ev, window, cx| on_close_btn(ev, window, cx)),
                                "Close (Esc)",
                            ),
                        ),
                )
                .child(div().p(px(16.0)).child(body)),
        )
}

fn field_input(label: &str, state: &Entity<InputState>, p: &StudioPalette) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(px(4.0))
        .child(
            div()
                .text_size(px(11.5))
                .text_color(p.text_muted)
                .child(label.to_string()),
        )
        .child(Input::new(state).xsmall())
}

/// Clean horizontal multi-step progress indicator (Download -> Extract -> Install -> Restart).
fn render_step_track(
    id_prefix: &'static str,
    steps: &[(&'static str, &'static str)],
    active_idx: usize,
    spinning: bool,
    p: &StudioPalette,
) -> Div {
    let mut row = div().w_full().flex().items_center().gap(px(4.0));
    for (idx, (num, label)) in steps.iter().enumerate() {
        let is_done = idx < active_idx;
        let is_active = idx == active_idx;
        let circle = if is_done {
            div()
                .size(px(18.0))
                .flex_shrink_0()
                .rounded(px(999.0))
                .bg(p.success_bg)
                .border_1()
                .border_color(p.success_border)
                .flex()
                .items_center()
                .justify_center()
                .child(studio_svg(IconName::Check, 10.5).text_color(p.success))
        } else if is_active {
            let base = div()
                .size(px(18.0))
                .flex_shrink_0()
                .rounded(px(999.0))
                .bg(p.primary_bg)
                .border_1()
                .border_color(p.primary_border)
                .flex()
                .items_center()
                .justify_center();
            if spinning {
                base.child(studio_spinner(
                    SharedString::from(format!("{id_prefix}-{idx}")),
                    11.0,
                    p.primary,
                ))
            } else {
                base.text_size(px(9.5))
                    .font_weight(FontWeight::BOLD)
                    .text_color(p.primary)
                    .child(*num)
            }
        } else {
            div()
                .size(px(18.0))
                .flex_shrink_0()
                .rounded(px(999.0))
                .bg(p.bg_segmented)
                .border_1()
                .border_color(p.border)
                .flex()
                .items_center()
                .justify_center()
                .text_size(px(9.5))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(p.text_dim)
                .child(*num)
        };

        let text_color = if is_done {
            p.success
        } else if is_active {
            p.text_main
        } else {
            p.text_dim
        };

        row = row.child(
            div()
                .flex()
                .items_center()
                .gap(px(5.0))
                .child(circle)
                .child(
                    div()
                        .text_size(px(11.0))
                        .font_weight(if is_active {
                            FontWeight::SEMIBOLD
                        } else {
                            FontWeight::MEDIUM
                        })
                        .text_color(text_color)
                        .whitespace_nowrap()
                        .child(*label),
                ),
        );

        if idx + 1 < steps.len() {
            row = row.child(
                div()
                    .flex_1()
                    .h(px(1.5))
                    .rounded(px(999.0))
                    .bg(if is_done { p.success_border } else { p.border }),
            );
        }
    }
    row
}

/// Compact 2x2 health tile for the Runtime & Dependency Download page.
fn component_status_tile(
    title: &str,
    status: &str,
    detail: &str,
    ok: bool,
    p: &StudioPalette,
) -> Div {
    let dot_color = if ok { p.success } else { p.warning };
    div()
        .flex_1()
        .min_w_0()
        .p(px(9.0))
        .rounded(px(7.0))
        .bg(p.bg_elevated)
        .border_1()
        .border_color(p.border)
        .flex()
        .flex_col()
        .gap(px(3.0))
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(6.0))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .child(div().size(px(6.5)).rounded(px(999.0)).bg(dot_color))
                        .child(
                            div()
                                .text_size(px(11.5))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(p.text_main)
                                .child(title.to_string()),
                        ),
                )
                .child(
                    div()
                        .text_size(px(10.5))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(dot_color)
                        .whitespace_nowrap()
                        .child(status.to_string()),
                ),
        )
        .child(
            div()
                .text_size(px(10.5))
                .text_color(p.text_dim)
                .overflow_hidden()
                .text_ellipsis()
                .whitespace_nowrap()
                .child(detail.to_string()),
        )
}

/// Inline status pill for Settings -> Runtime overview card.
fn status_chip(label: &str, value: &str, ok: bool, p: &StudioPalette) -> Div {
    let dot = if ok { p.success } else { p.warning };
    div()
        .px(px(8.0))
        .py(px(3.0))
        .rounded(px(5.0))
        .bg(p.bg_segmented)
        .border_1()
        .border_color(p.border)
        .flex()
        .items_center()
        .gap(px(5.0))
        .text_size(px(11.0))
        .child(div().size(px(5.5)).rounded(px(999.0)).bg(dot))
        .child(div().text_color(p.text_dim).child(format!("{label}:")))
        .child(
            div()
                .font_weight(FontWeight::MEDIUM)
                .text_color(p.text_main)
                .child(value.to_string()),
        )
}

fn path_row(
    label: &str,
    value: &str,
    btn_id: &'static str,
    btn_label: &'static str,
    p: &StudioPalette,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> Div {
    studio_card(p)
        .flex()
        .flex_col()
        .gap(px(4.0))
        .child(
            div()
                .text_size(px(11.0))
                .text_color(p.text_dim)
                .child(label.to_string()),
        )
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.0))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .overflow_hidden()
                        .text_ellipsis()
                        .whitespace_nowrap()
                        .text_size(px(12.0))
                        .text_color(if value.is_empty() { p.text_dim } else { p.text_main })
                        .child(if value.is_empty() {
                            "Not selected".to_string()
                        } else {
                            value.to_string()
                        }),
                )
                .child(
                    studio_btn(btn_id, btn_label, PillVariant::Default, false, p)
                        .on_click(on_click),
                ),
        )
}
