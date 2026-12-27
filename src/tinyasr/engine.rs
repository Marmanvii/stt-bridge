//! TinyASR model loading, language selection and transcript shaping.

use super::models;
use crate::config::{Config, ModelEntry};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Clone, Debug, PartialEq)]
pub struct TranscriptWord {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub join: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TranscriptSegment {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub words: Vec<TranscriptWord>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TranscriptChannel {
    pub transcript: String,
    pub language: String,
    pub words: Vec<TranscriptWord>,
    pub segments: Vec<TranscriptSegment>,
    pub notes: Vec<String>,
    pub duration: f64,
}

impl Default for TranscriptChannel {
    fn default() -> Self {
        Self {
            transcript: String::new(),
            language: "auto".to_string(),
            words: Vec::new(),
            segments: Vec::new(),
            notes: Vec::new(),
            duration: 0.0,
        }
    }
}

struct Loaded {
    models: tinyasr::Models,
    lid: Option<tinyasr::lid::Model>,
    languages: Vec<String>,
    last_language: Option<String>,
}

pub struct Engine {
    entry: ModelEntry,
    config: Config,
    loaded: Option<Loaded>,
    last_activity: Option<Instant>,
}

impl Engine {
    pub fn new(entry: ModelEntry, config: Config) -> Self {
        Self {
            entry,
            config,
            loaded: None,
            last_activity: None,
        }
    }

    pub fn model_id(&self) -> &str {
        &self.entry.id
    }

    pub fn loaded(&self) -> bool {
        self.loaded.is_some()
    }

    pub fn idle_secs(&self) -> Option<f64> {
        self.last_activity
            .map(|at| (at.elapsed().as_secs_f64() * 10.0).round() / 10.0)
    }

    pub fn unload_if_idle(&mut self) -> bool {
        if self.config.idle_secs == 0 || self.loaded.is_none() {
            return false;
        }
        let Some(last) = self.last_activity else {
            return false;
        };
        if last.elapsed().as_secs() < self.config.idle_secs {
            return false;
        }
        self.loaded = None;
        true
    }

    fn load(&mut self) -> Result<(), String> {
        if self.loaded.is_some() {
            return Ok(());
        }
        if !models::is_cached(&self.entry) {
            return Err(
                "TinyASR model files are missing. Download the model in Settings and try again."
                    .to_string(),
            );
        }
        let dir = models::model_dir();
        let mut asr: Option<PathBuf> = None;
        let mut vad: Option<PathBuf> = None;
        let mut para: Option<PathBuf> = None;
        let mut lid: Option<PathBuf> = None;
        for file in &self.entry.files {
            let name = models::runtime_name(file).map_err(|err| format!("{err}"))?;
            let path = dir.join(&name);
            if name.ends_with(".tzf") {
                asr = Some(path);
            } else if name.ends_with(".onnx") {
                vad = Some(path);
            } else if name.ends_with(".tpar") {
                para = Some(path);
            } else if name.ends_with(".bin") {
                lid = Some(path);
            }
        }
        let asr = asr.ok_or_else(|| "TinyASR model has no .tzf recognizer file".to_string())?;
        let vad = vad.ok_or_else(|| "TinyASR model has no VAD file".to_string())?;
        let mut model = tinyasr::Models::load_file(&asr, &vad)
            .map_err(|err| format!("could not load TinyASR model: {err}"))?;
        if let Some(para) = para.as_deref() {
            model
                .set_para_file(Some(para))
                .map_err(|err| format!("could not load TinyASR paragraph model: {err}"))?;
        }
        let threads = std::thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1)
            .clamp(1, 4);
        model.set_threads(threads);
        let languages: Vec<String> = model.langs().into_iter().map(str::to_string).collect();
        if languages.is_empty() {
            return Err("TinyASR model has no languages".to_string());
        }

        let lid_model = if let Some(path) = lid.as_deref() {
            let vad_bytes = std::fs::read(&vad)
                .map_err(|err| format!("could not read TinyASR VAD file: {err}"))?;
            let mut lid_model = tinyasr::lid::Model::from_file(path)
                .map_err(|err| format!("could not load TinyASR language model: {err}"))?;
            lid_model
                .set_vad(&vad_bytes)
                .map_err(|err| format!("could not load TinyASR language VAD: {err}"))?;
            lid_model.set_threads(threads);
            Some(lid_model)
        } else {
            None
        };

        self.loaded = Some(Loaded {
            models: model,
            lid: lid_model,
            languages,
            last_language: None,
        });
        Ok(())
    }

    fn language_from_pack(&self, requested: &str) -> Result<String, String> {
        let languages = self
            .loaded
            .as_ref()
            .map(|loaded| loaded.languages.as_slice())
            .unwrap_or(&[]);
        let requested = requested.trim();
        if requested.contains(',') {
            return Err("TinyASR recognizes one language at a time, not a list".to_string());
        }
        for language in languages {
            if language.eq_ignore_ascii_case(requested) {
                return Ok(language.clone());
            }
        }
        let prefix = format!("{}-", requested.to_ascii_lowercase());
        for language in languages {
            if language.to_ascii_lowercase().starts_with(&prefix) {
                return Ok(language.clone());
            }
        }
        Err(format!(
            "language {requested} is not in this TinyASR model ({})",
            languages.join(", ")
        ))
    }

    fn resolve_language(&mut self, requested: Option<&str>, pcm: &[f32]) -> Result<String, String> {
        let forced = self.config.language.trim();
        let input = if forced.is_empty() {
            requested.unwrap_or("")
        } else {
            forced
        };
        if let Some(code) = normalize_language(input) {
            let language = self.language_from_pack(&code)?;
            self.remember_language(&language);
            return Ok(language);
        }

        let detected = self.loaded.as_ref().and_then(|loaded| {
            let lid = loaded.lid.as_ref()?;
            let candidates: Vec<&str> = loaded.languages.iter().map(String::as_str).collect();
            lid.detect(pcm, &candidates)
        });
        if let Some((detected, probability)) = detected {
            let language = self.language_from_pack(&detected)?;
            if pcm.len() >= 16_000 && probability >= 0.6 {
                self.remember_language(&language);
            }
            return Ok(language);
        }

        if let Some(loaded) = self.loaded.as_ref() {
            if let Some(previous) = loaded.last_language.as_ref() {
                return Ok(previous.clone());
            }
            if let Some(first) = loaded.languages.first() {
                return Ok(first.clone());
            }
        }
        Err("TinyASR model has no language to use".to_string())
    }

    fn remember_language(&mut self, language: &str) {
        if let Some(loaded) = self.loaded.as_mut() {
            loaded.last_language = Some(language.to_string());
        }
    }

    /// Transcribe one mono 16 kHz clip.
    pub fn transcribe(
        &mut self,
        pcm: &[f32],
        duration: f64,
        requested_language: Option<&str>,
    ) -> Result<TranscriptChannel, String> {
        self.load()?;
        if pcm.is_empty() {
            self.last_activity = Some(Instant::now());
            return Ok(TranscriptChannel {
                duration,
                ..TranscriptChannel::default()
            });
        }
        let language = self.resolve_language(requested_language, pcm)?;
        let pieces = {
            let loaded = self
                .loaded
                .as_ref()
                .ok_or_else(|| "TinyASR model is not loaded".to_string())?;
            let mut transcription =
                tinyasr::Transcription::new(&loaded.models, &language, tinyasr::DEFAULT_BEAM)
                    .map_err(|err| format!("TinyASR could not start transcription: {err}"))?;
            transcription.push(pcm);
            transcription.finish();
            let mut pieces = Vec::new();
            for piece in transcription {
                pieces.push(piece);
            }
            pieces
        };
        self.last_activity = Some(Instant::now());

        let (segments, words) = segments_from_pieces(&pieces);
        let transcript = segments
            .iter()
            .map(|segment| segment.text.as_str())
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        Ok(TranscriptChannel {
            transcript,
            language,
            words,
            segments,
            notes: Vec::new(),
            duration,
        })
    }
}

/// Map TinyASR words into sentence-like segments, splitting on paragraph words.
pub fn segments_from_pieces(
    pieces: &[Vec<tinyasr::Word>],
) -> (Vec<TranscriptSegment>, Vec<TranscriptWord>) {
    let mut segments = Vec::new();
    let mut all_words = Vec::new();

    for piece in pieces {
        let mut current: Vec<TranscriptWord> = Vec::new();
        let mut flush = |current: &mut Vec<TranscriptWord>,
                         segments: &mut Vec<TranscriptSegment>| {
            if current.is_empty() {
                return;
            }
            let text = join_words(current);
            if text.is_empty() {
                current.clear();
                return;
            }
            let start = current.first().map(|word| word.start).unwrap_or(0.0);
            let end = current.last().map(|word| word.end).unwrap_or(start);
            let words = std::mem::take(current);
            all_words.extend(words.iter().cloned());
            segments.push(TranscriptSegment {
                text,
                start,
                end,
                words,
            });
        };

        for word in piece {
            if word.text.contains('\n') {
                flush(&mut current, &mut segments);
                continue;
            }
            if word.text.trim().is_empty() {
                continue;
            }
            current.push(TranscriptWord {
                text: word.text.clone(),
                start: word.start as f64,
                end: word.end as f64,
                join: word.join,
            });
        }
        flush(&mut current, &mut segments);
    }

    (segments, all_words)
}

fn join_words(words: &[TranscriptWord]) -> String {
    let mut text = String::new();
    for (index, word) in words.iter().enumerate() {
        let value = word.text.trim();
        if value.is_empty() {
            continue;
        }
        if index > 0 && !word.join && !text.is_empty() {
            text.push(' ');
        }
        text.push_str(value);
    }
    text
}

/// Normalize common language names and ISO 639-3 codes to ISO 639-1.
pub fn normalize_language(input: &str) -> Option<String> {
    let lower = input.trim().to_ascii_lowercase();
    if lower.is_empty() || lower == "auto" {
        return None;
    }
    const ALIASES: &[(&str, &str)] = &[
        ("english", "en"),
        ("eng", "en"),
        ("spanish", "es"),
        ("castilian", "es"),
        ("spa", "es"),
        ("german", "de"),
        ("deu", "de"),
        ("ger", "de"),
        ("french", "fr"),
        ("fra", "fr"),
        ("fre", "fr"),
        ("italian", "it"),
        ("ita", "it"),
        ("portuguese", "pt"),
        ("por", "pt"),
        ("dutch", "nl"),
        ("nld", "nl"),
        ("dut", "nl"),
        ("polish", "pl"),
        ("pol", "pl"),
        ("greek", "el"),
        ("ell", "el"),
        ("gre", "el"),
        ("arabic", "ar"),
        ("ara", "ar"),
        ("japanese", "ja"),
        ("jpn", "ja"),
        ("korean", "ko"),
        ("kor", "ko"),
        ("vietnamese", "vi"),
        ("vie", "vi"),
        ("chinese", "zh"),
        ("mandarin", "zh"),
        ("zho", "zh"),
        ("chi", "zh"),
    ];
    let base = lower.split(['-', '_']).next().unwrap_or(&lower);
    for (alias, code) in ALIASES {
        if lower == *alias || base == *alias {
            return Some((*code).to_string());
        }
    }
    if base.len() == 2 && base.chars().all(|ch| ch.is_ascii_alphabetic()) {
        return Some(base.to_string());
    }
    Some(lower)
}

#[cfg(test)]
mod tests {
    use super::{join_words, normalize_language, segments_from_pieces, TranscriptWord};

    fn word(text: &str, start: f32, end: f32, join: bool) -> tinyasr::Word {
        tinyasr::Word {
            text: text.to_string(),
            start,
            end,
            join,
        }
    }

    #[test]
    fn normalizes_language_aliases() {
        assert_eq!(normalize_language("English"), Some("en".to_string()));
        assert_eq!(normalize_language("spa"), Some("es".to_string()));
        assert_eq!(normalize_language("es-CL"), Some("es".to_string()));
        assert_eq!(normalize_language("auto"), None);
        assert_eq!(normalize_language(""), None);
    }

    #[test]
    fn maps_words_into_segments_and_paragraphs() {
        let pieces = vec![
            vec![
                word("Hello", 0.0, 0.4, false),
                word("world", 0.45, 0.8, false),
                word("!", 0.8, 0.8, true),
                word("\n", 0.9, 0.9, true),
                word("Next", 1.0, 1.2, false),
            ],
            vec![word("line", 1.5, 1.8, false), word(".", 1.8, 1.8, true)],
        ];
        let (segments, words) = segments_from_pieces(&pieces);
        assert_eq!(segments.len(), 3);
        assert_eq!(segments[0].text, "Hello world!");
        assert_eq!(segments[1].text, "Next");
        assert_eq!(segments[2].text, "line.");
        assert_eq!(words.len(), 6);
        assert_eq!(segments[0].start, 0.0);
        assert!((segments[0].end - 0.8).abs() < 1e-6);
    }

    #[test]
    fn join_respects_no_space_flag() {
        let words = vec![
            TranscriptWord {
                text: "can".into(),
                start: 0.0,
                end: 0.1,
                join: false,
            },
            TranscriptWord {
                text: "'t".into(),
                start: 0.1,
                end: 0.2,
                join: true,
            },
        ];
        assert_eq!(join_words(&words), "can't");
    }
}
