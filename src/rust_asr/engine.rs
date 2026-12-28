//! Native Rust ASR engine adapters for Cohere, Parakeet, Whisper and Qwen3-ASR.

use super::diarize::{apply_diarization, Diarizer};
use super::models::{ensure_qwen_tokenizer, model_dir_for, shared_diarizer_path};
use super::types::{
    Capabilities, RequestOptions, TranscriptChannel, TranscriptSegment, TranscriptWord,
};
use crate::config::{Config, ModelEntry};
use parakeet_rs::{TimestampMode, Transcriber};
use std::path::{Path, PathBuf};
use std::time::Instant;

const COHERE_LANGUAGES: &[&str] = &[
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];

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
    ("hindi", "hi"),
    ("hin", "hi"),
    ("russian", "ru"),
    ("rus", "ru"),
    ("turkish", "tr"),
    ("tur", "tr"),
    ("ukrainian", "uk"),
    ("ukr", "uk"),
    ("indonesian", "id"),
    ("ind", "id"),
    ("thai", "th"),
    ("tha", "th"),
    ("czech", "cs"),
    ("ces", "cs"),
    ("swedish", "sv"),
    ("swe", "sv"),
    ("norwegian", "no"),
    ("nor", "no"),
    ("danish", "da"),
    ("dan", "da"),
    ("finnish", "fi"),
    ("fin", "fi"),
    ("romanian", "ro"),
    ("ron", "ro"),
    ("hungarian", "hu"),
    ("hun", "hu"),
    ("malay", "ms"),
    ("msa", "ms"),
    ("bengali", "bn"),
    ("ben", "bn"),
    ("tamil", "ta"),
    ("tam", "ta"),
    ("telugu", "te"),
    ("tel", "te"),
    ("persian", "fa"),
    ("fas", "fa"),
    ("hebrew", "he"),
    ("heb", "he"),
    ("catalan", "ca"),
    ("cat", "ca"),
    ("tagalog", "tl"),
    ("tgl", "tl"),
    ("filipino", "tl"),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Cohere,
    Parakeet,
    Whisper,
    Qwen,
}

pub fn family_for(model_id: &str) -> Option<Family> {
    let id = model_id.to_ascii_lowercase();
    if id.contains("qwen") {
        Some(Family::Qwen)
    } else if id.contains("parakeet") {
        Some(Family::Parakeet)
    } else if id.contains("cohere") {
        Some(Family::Cohere)
    } else if id.contains("whisper") {
        Some(Family::Whisper)
    } else {
        None
    }
}

pub fn normalize_language(input: &str) -> Option<String> {
    let lower = input.trim().to_ascii_lowercase();
    if lower.is_empty() || lower == "auto" {
        return None;
    }
    let base = lower.split(['-', '_']).next().unwrap_or(&lower);
    for (alias, code) in ALIASES {
        if lower == *alias || base == *alias {
            return Some((*code).to_string());
        }
    }
    if base.len() == 2 && base.chars().all(|ch| ch.is_ascii_alphabetic()) {
        return Some(base.to_string());
    }
    None
}

fn language_name(code: &str) -> Option<&'static str> {
    ALIASES
        .iter()
        .find(|(_, alias_code)| *alias_code == code)
        .map(|(name, _)| *name)
}

fn is_closing_punct(ch: char) -> bool {
    matches!(
        ch,
        ',' | '.' | '!' | '?' | ';' | ':' | ')' | ']' | '}' | '%' | '”' | '’' | '」' | '』' | '）'
    )
}

fn is_opening_punct(ch: char) -> bool {
    matches!(ch, '(' | '[' | '{' | '¿' | '¡' | '“' | '「' | '『' | '（')
}

fn is_closer(text: &str) -> bool {
    let trimmed = text.trim();
    !trimmed.is_empty()
        && trimmed
            .chars()
            .all(|ch| matches!(ch, '"' | '\'' | ')' | '”' | '’' | '」' | '』' | '）'))
}

pub fn word_join(prev: Option<&str>, text: &str) -> bool {
    let value = text.trim();
    if value.is_empty() {
        return true;
    }
    if value.chars().next().is_some_and(is_closing_punct) {
        return true;
    }
    prev.and_then(|prev| prev.trim().chars().last())
        .is_some_and(is_opening_punct)
}

pub fn join_words(words: &[TranscriptWord]) -> String {
    let mut text = String::new();
    for word in words {
        let value = word.text.trim();
        if value.is_empty() {
            continue;
        }
        if !text.is_empty() && !word.join {
            text.push(' ');
        }
        text.push_str(value);
    }
    text
}

pub fn timed_tokens_to_words(tokens: &[(String, f64, f64)]) -> Vec<TranscriptWord> {
    let mut words = Vec::with_capacity(tokens.len());
    for (text, start, end) in tokens {
        let value = text.trim();
        if value.is_empty() {
            continue;
        }
        let join = word_join(
            words.last().map(|word: &TranscriptWord| word.text.as_str()),
            value,
        );
        words.push(TranscriptWord {
            text: value.to_string(),
            start: *start,
            end: *end,
            join,
        });
    }
    words
}

fn words_from_timed(tokens: &[parakeet_rs::TimedToken]) -> Vec<TranscriptWord> {
    let items: Vec<(String, f64, f64)> = tokens
        .iter()
        .map(|token| (token.text.clone(), token.start as f64, token.end as f64))
        .collect();
    timed_tokens_to_words(&items)
}

pub fn words_from_whisper_tokens(tokens: &[(String, f64, f64)]) -> Vec<TranscriptWord> {
    let mut words = Vec::new();
    let mut current = String::new();
    let mut start = 0.0;
    let mut end = 0.0;
    let mut last_text: Option<String> = None;
    for (raw, token_start, token_end) in tokens {
        let piece = raw.trim();
        if piece.is_empty() {
            continue;
        }
        let starts_word = raw.chars().next().is_some_and(char::is_whitespace)
            || raw.starts_with('▁')
            || (piece.len() == 1
                && piece.chars().all(|ch| ch.is_ascii_punctuation())
                && piece != "-");
        if !current.is_empty() && starts_word {
            let join = word_join(last_text.as_deref(), &current);
            words.push(TranscriptWord {
                text: std::mem::take(&mut current),
                start,
                end,
                join,
            });
            last_text = words.last().map(|word| word.text.clone());
        }
        if current.is_empty() {
            start = *token_start;
        }
        current.push_str(piece);
        end = *token_end;
    }
    if !current.is_empty() {
        let join = word_join(last_text.as_deref(), &current);
        words.push(TranscriptWord {
            text: current,
            start,
            end,
            join,
        });
    }
    words
}

pub fn interpolate_words(text: &str, start: f64, end: f64) -> Vec<TranscriptWord> {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    if tokens.is_empty() {
        return Vec::new();
    }
    let span = (end - start).max(0.0);
    let total: usize = tokens.iter().map(|token| token.chars().count()).sum();
    if total == 0 || span <= 0.0 {
        return Vec::new();
    }
    let mut cursor = start;
    let mut words = Vec::with_capacity(tokens.len());
    for (index, token) in tokens.iter().enumerate() {
        let share = token.chars().count() as f64 / total as f64 * span;
        let word_end = if index + 1 == tokens.len() {
            end
        } else {
            cursor + share
        };
        words.push(TranscriptWord {
            text: (*token).to_string(),
            start: (cursor * 1000.0).round() / 1000.0,
            end: (word_end * 1000.0).round() / 1000.0,
            join: false,
        });
        cursor = word_end;
    }
    for index in 1..words.len() {
        let prev = words[index - 1].text.clone();
        words[index].join = word_join(Some(&prev), &words[index].text);
    }
    words
}

fn flush_segment(current: &mut Vec<TranscriptWord>, segments: &mut Vec<TranscriptSegment>) {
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
    segments.push(TranscriptSegment {
        text,
        start,
        end,
        words,
        speaker: None,
    });
}

pub fn segments_from_words(
    words: &[TranscriptWord],
    duration: f64,
    fallback_text: &str,
) -> Vec<TranscriptSegment> {
    if words.is_empty() {
        let text = fallback_text.trim();
        if text.is_empty() {
            return Vec::new();
        }
        return vec![TranscriptSegment {
            text: text.to_string(),
            start: 0.0,
            end: duration,
            words: interpolate_words(text, 0.0, duration),
            speaker: None,
        }];
    }
    let mut segments = Vec::new();
    let mut current: Vec<TranscriptWord> = Vec::new();
    for word in words {
        if let Some(prev) = current.last() {
            let pause = word.start - prev.end;
            let last_meaningful = current
                .iter()
                .rev()
                .find(|candidate| !is_closer(&candidate.text))
                .map(|candidate| candidate.text.as_str())
                .unwrap_or("");
            let ends_sentence = last_meaningful.ends_with(['.', '?', '!', '。', '？', '！']);
            if (ends_sentence && !is_closer(&word.text)) || pause > 0.8 {
                flush_segment(&mut current, &mut segments);
            }
        }
        current.push(word.clone());
    }
    flush_segment(&mut current, &mut segments);
    segments
}

enum Loaded {
    Cohere(Box<parakeet_rs::CohereASR>),
    Parakeet(Box<parakeet_rs::ParakeetTDT>),
    Whisper(Box<whisper_rs::WhisperContext>),
    Qwen(Box<qwen3_asr::AsrInference>),
}

pub struct Engine {
    entry: ModelEntry,
    config: Config,
    loaded: Option<Loaded>,
    diarizer: Option<Diarizer>,
    last_activity: Option<Instant>,
}

impl Engine {
    pub fn new(entry: ModelEntry, config: Config) -> Self {
        Self {
            entry,
            config,
            loaded: None,
            diarizer: None,
            last_activity: None,
        }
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
        self.diarizer = None;
        true
    }

    pub fn capabilities(&self) -> Capabilities {
        let family = family_for(&self.entry.id);
        Capabilities {
            language: !matches!(family, Some(Family::Parakeet)),
            transcript_mode: matches!(family, Some(Family::Cohere)),
            word_timestamps: !matches!(family, Some(Family::Qwen)),
            hotwords: matches!(family, Some(Family::Parakeet)),
            segments: true,
            diarize: true,
        }
    }

    fn ensure_loaded(&mut self, family: Family) -> Result<(), String> {
        if self.loaded.is_some() {
            return Ok(());
        }
        let dir = model_dir_for(&self.entry.id);
        let loaded = match family {
            Family::Cohere => Loaded::Cohere(Box::new(
                parakeet_rs::CohereASR::from_pretrained(dir, Some(super::ort_execution_config()?))
                    .map_err(|err| format!("could not load Cohere ASR model: {err}"))?,
            )),
            Family::Parakeet => Loaded::Parakeet(Box::new(
                parakeet_rs::ParakeetTDT::from_pretrained(
                    dir,
                    Some(super::ort_execution_config()?),
                )
                .map_err(|err| format!("could not load Parakeet TDT model: {err}"))?,
            )),
            Family::Whisper => {
                let bin = find_whisper_bin(dir.as_path())?;
                Loaded::Whisper(Box::new(
                    whisper_rs::WhisperContext::new_with_params(
                        bin,
                        whisper_rs::WhisperContextParameters::default(),
                    )
                    .map_err(|err| format!("could not load Whisper model: {err}"))?,
                ))
            }
            Family::Qwen => {
                ensure_qwen_tokenizer(dir.as_path())
                    .map_err(|err| format!("could not prepare Qwen tokenizer: {err}"))?;
                Loaded::Qwen(Box::new(
                    qwen3_asr::AsrInference::load(dir.as_path(), qwen3_asr::best_device())
                        .map_err(|err| format!("could not load Qwen3-ASR model: {err}"))?,
                ))
            }
        };
        self.loaded = Some(loaded);
        Ok(())
    }

    fn apply_diarization_if_requested(&mut self, pcm: &[f32], channel: &mut TranscriptChannel) {
        let path = shared_diarizer_path();
        if !path.exists() {
            channel.notes.push(format!(
                "diarization unavailable: diarizer file missing ({})",
                path.display()
            ));
            return;
        }
        if self.diarizer.is_none() {
            match Diarizer::load(path.as_path()) {
                Ok(diarizer) => self.diarizer = Some(diarizer),
                Err(err) => {
                    channel
                        .notes
                        .push(format!("diarization unavailable: {err}"));
                    return;
                }
            }
        }
        let ranges = match self.diarizer.as_mut() {
            Some(diarizer) => match diarizer.ranges(pcm) {
                Ok(ranges) => ranges,
                Err(err) => {
                    channel
                        .notes
                        .push(format!("diarization unavailable: {err}"));
                    return;
                }
            },
            None => return,
        };
        if !ranges.is_empty() {
            apply_diarization(channel, &ranges);
        }
    }

    pub fn transcribe(
        &mut self,
        pcm: &[f32],
        duration: f64,
        options: &RequestOptions,
    ) -> Result<TranscriptChannel, String> {
        let family = family_for(&self.entry.id)
            .ok_or_else(|| format!("unsupported Rust ASR model: {}", self.entry.id))?;
        self.ensure_loaded(family)?;
        self.last_activity = Some(Instant::now());
        if pcm.is_empty() {
            return Ok(TranscriptChannel {
                duration,
                language: "auto".into(),
                ..TranscriptChannel::default()
            });
        }

        let requested = if !self.config.language.trim().is_empty() {
            self.config.language.trim()
        } else {
            options.language.as_deref().unwrap_or("")
        };
        let forced_code = normalize_language(requested);
        let mode = options.transcript_mode.trim().to_ascii_lowercase();
        let mode = if mode.is_empty() {
            "clean".to_string()
        } else {
            mode
        };
        let mut notes = Vec::new();

        let cohere_lang = match family {
            Family::Cohere => match forced_code.as_deref() {
                Some(code) if COHERE_LANGUAGES.contains(&code) => forced_code.clone(),
                Some(_) => {
                    notes.push(format!(
                        "language {} ignored; model detects it",
                        requested.trim()
                    ));
                    None
                }
                None => None,
            },
            Family::Parakeet => {
                if let Some(code) = &forced_code {
                    notes.push(format!("language {code} ignored; model detects it"));
                }
                None
            }
            Family::Whisper | Family::Qwen => forced_code.clone(),
        };

        if mode == "verbatim" && family != Family::Cohere {
            notes.push(
                "verbatim requested; model has no transcript_mode (fillers kept)".to_string(),
            );
        }
        if !options.hotwords.is_empty() && family != Family::Parakeet {
            notes.push("hotwords ignored; model has no vocabulary bias".to_string());
        }

        let (transcript, language, segments) = match family {
            Family::Cohere => {
                let Some(Loaded::Cohere(model)) = self.loaded.as_mut() else {
                    return Err("Cohere ASR model is not loaded".to_string());
                };
                let transcript_mode = if mode == "verbatim" {
                    parakeet_rs::TranscriptMode::Verbatim
                } else {
                    parakeet_rs::TranscriptMode::Clean
                };
                let result = model
                    .transcribe(
                        pcm,
                        cohere_lang.as_deref(),
                        transcript_mode,
                        Some(TimestampMode::Words),
                    )
                    .map_err(|err| format!("Cohere transcription failed: {err}"))?;
                let words = words_from_timed(&result.tokens);
                if words.is_empty() && !result.text.trim().is_empty() {
                    notes.push("word timings interpolated from segments".to_string());
                }
                let segments = segments_from_words(&words, duration, &result.text);
                let transcript = if result.text.trim().is_empty() {
                    join_words(&words)
                } else {
                    result.text.trim().to_string()
                };
                let language = cohere_lang.unwrap_or_else(|| "auto".to_string());
                (transcript, language, segments)
            }
            Family::Parakeet => {
                let Some(Loaded::Parakeet(model)) = self.loaded.as_mut() else {
                    return Err("Parakeet TDT model is not loaded".to_string());
                };
                let hotwords: Vec<&str> = options.hotwords.iter().map(String::as_str).collect();
                model.set_hotwords(&hotwords, 1.0);
                let result = model
                    .transcribe_samples(pcm.to_vec(), 16_000, 1, Some(TimestampMode::Words))
                    .map_err(|err| format!("Parakeet transcription failed: {err}"))?;
                let words = words_from_timed(&result.tokens);
                if words.is_empty() && !result.text.trim().is_empty() {
                    notes.push("word timings interpolated from segments".to_string());
                }
                let segments = segments_from_words(&words, duration, &result.text);
                let transcript = if result.text.trim().is_empty() {
                    join_words(&words)
                } else {
                    result.text.trim().to_string()
                };
                (transcript, "auto".to_string(), segments)
            }
            Family::Whisper => {
                let Some(Loaded::Whisper(ctx)) = self.loaded.as_ref() else {
                    return Err("Whisper model is not loaded".to_string());
                };
                let mut state = ctx
                    .create_state()
                    .map_err(|err| format!("could not create Whisper state: {err}"))?;
                let threads = std::thread::available_parallelism()
                    .map(|count| count.get())
                    .unwrap_or(1)
                    .clamp(1, 4) as i32;
                let mut params =
                    whisper_rs::FullParams::new(whisper_rs::SamplingStrategy::BeamSearch {
                        beam_size: 5,
                        patience: -1.0,
                    });
                params.set_language(forced_code.as_deref());
                params.set_token_timestamps(true);
                params.set_n_threads(threads);
                params.set_print_special(false);
                params.set_print_progress(false);
                params.set_print_realtime(false);
                params.set_print_timestamps(false);
                state
                    .full(params, pcm)
                    .map_err(|err| format!("Whisper transcription failed: {err}"))?;
                let detected =
                    whisper_rs::get_lang_str(state.full_lang_id_from_state()).map(str::to_string);
                let language = forced_code
                    .clone()
                    .or(detected)
                    .unwrap_or_else(|| "auto".to_string());
                let mut segments = Vec::new();
                let mut interpolated = false;
                for index in 0..state.full_n_segments() {
                    let Some(segment) = state.get_segment(index) else {
                        continue;
                    };
                    let text = segment
                        .to_str_lossy()
                        .map_err(|err| format!("Whisper segment text unavailable: {err}"))?
                        .trim()
                        .to_string();
                    if text.is_empty() {
                        continue;
                    }
                    let start = segment.start_timestamp() as f64 / 100.0;
                    let end = segment.end_timestamp() as f64 / 100.0;
                    let mut tokens = Vec::new();
                    for token_index in 0..segment.n_tokens() {
                        let Some(token) = segment.get_token(token_index) else {
                            continue;
                        };
                        let Ok(raw) = token.to_str_lossy() else {
                            continue;
                        };
                        let data = token.token_data();
                        if data.p == 0.0 || raw.contains("<|") {
                            continue;
                        }
                        tokens.push((
                            raw.into_owned(),
                            data.t0 as f64 / 100.0,
                            data.t1 as f64 / 100.0,
                        ));
                    }
                    let mut words = words_from_whisper_tokens(&tokens);
                    if words.is_empty() {
                        words = interpolate_words(&text, start, end);
                        interpolated = interpolated || !words.is_empty();
                    }
                    segments.push(TranscriptSegment {
                        text,
                        start,
                        end,
                        words,
                        speaker: None,
                    });
                }
                if interpolated {
                    notes.push("word timings interpolated from segments".to_string());
                }
                let transcript = segments
                    .iter()
                    .map(|segment| segment.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" ")
                    .trim()
                    .to_string();
                (transcript, language, segments)
            }
            Family::Qwen => {
                let Some(Loaded::Qwen(model)) = self.loaded.as_ref() else {
                    return Err("Qwen3-ASR model is not loaded".to_string());
                };
                let mut qwen_options = qwen3_asr::TranscribeOptions::default();
                qwen_options.max_new_tokens = 512;
                qwen_options.language = forced_code
                    .as_deref()
                    .map(|code| language_name(code).unwrap_or(code).to_string());
                let result = model
                    .transcribe_samples(pcm, qwen_options)
                    .map_err(|err| format!("Qwen3-ASR transcription failed: {err}"))?;
                let text = result.text.trim().to_string();
                let words = interpolate_words(&text, 0.0, duration);
                if !words.is_empty() {
                    notes.push("word timings interpolated from segments".to_string());
                }
                let segments = if text.is_empty() {
                    Vec::new()
                } else {
                    vec![TranscriptSegment {
                        text: text.clone(),
                        start: 0.0,
                        end: duration,
                        words,
                        speaker: None,
                    }]
                };
                let detected =
                    normalize_language(&result.language).unwrap_or_else(|| result.language.clone());
                let language =
                    if detected.is_empty() || detected == "unknown" || detected == "forced" {
                        forced_code.unwrap_or_else(|| "auto".to_string())
                    } else {
                        detected
                    };
                (text, language, segments)
            }
        };

        let words: Vec<TranscriptWord> = segments
            .iter()
            .flat_map(|segment| segment.words.iter().cloned())
            .collect();
        let transcript = if transcript.is_empty() {
            join_words(&words)
        } else {
            transcript
        };
        let mut channel = TranscriptChannel {
            transcript,
            language,
            words,
            segments,
            notes,
            duration,
        };
        if options.diarize {
            self.apply_diarization_if_requested(pcm, &mut channel);
        }
        channel.words = channel
            .segments
            .iter()
            .flat_map(|segment| segment.words.iter().cloned())
            .collect();
        Ok(channel)
    }
}

fn find_whisper_bin(dir: &Path) -> Result<PathBuf, String> {
    let entries = std::fs::read_dir(dir).map_err(|err| {
        format!(
            "could not list Whisper model directory {}: {err}",
            dir.display()
        )
    })?;
    let mut bins = Vec::new();
    for entry in entries {
        let entry =
            entry.map_err(|err| format!("could not read Whisper model directory: {err}"))?;
        let path = entry.path();
        if path.is_file()
            && path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("bin"))
        {
            bins.push(path);
        }
    }
    match bins.len() {
        1 => Ok(bins.remove(0)),
        0 => Err(format!(
            "no .bin Whisper model file found in {}",
            dir.display()
        )),
        _ => Err(format!(
            "expected one .bin Whisper model file in {}, found {}",
            dir.display(),
            bins.len()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        family_for, interpolate_words, join_words, normalize_language, segments_from_words,
        timed_tokens_to_words, word_join, words_from_whisper_tokens, Capabilities, Family,
    };
    use crate::config::ModelEntry;
    use crate::rust_asr::types::TranscriptWord;

    fn word(text: &str, start: f64, end: f64, join: bool) -> TranscriptWord {
        TranscriptWord {
            text: text.into(),
            start,
            end,
            join,
        }
    }

    #[test]
    fn selects_family_from_model_id() {
        assert_eq!(
            family_for("CohereLabs/cohere-transcribe-2.0"),
            Some(Family::Cohere)
        );
        assert_eq!(
            family_for("mlx-community/parakeet-tdt-0.6b-v3"),
            Some(Family::Parakeet)
        );
        assert_eq!(
            family_for("Systran/faster-whisper-large-v3"),
            Some(Family::Whisper)
        );
        assert_eq!(
            family_for("mlx-community/Qwen3-ASR-0.6B-8bit"),
            Some(Family::Qwen)
        );
        assert_eq!(family_for("unknown/model"), None);
    }

    #[test]
    fn capabilities_match_family() {
        let caps = |id: &str| {
            let engine = super::Engine::new(
                ModelEntry {
                    id: id.into(),
                    ..ModelEntry::default()
                },
                crate::config::Config::default(),
            );
            engine.capabilities()
        };
        let cohere = caps("CohereLabs/cohere-transcribe-2.0");
        assert!(cohere.language && cohere.transcript_mode && cohere.word_timestamps);
        assert!(!cohere.hotwords && cohere.segments && cohere.diarize);
        let parakeet = caps("mlx-community/parakeet-tdt-0.6b-v3");
        assert!(!parakeet.language && !parakeet.transcript_mode && parakeet.hotwords);
        let whisper = caps("Systran/faster-whisper-large-v3");
        assert!(whisper.language && !whisper.transcript_mode && whisper.word_timestamps);
        let qwen = caps("mlx-community/Qwen3-ASR-0.6B-8bit");
        assert!(qwen.language && !qwen.word_timestamps && !qwen.hotwords);
        assert!(Capabilities::default().diarize);
    }

    #[test]
    fn normalizes_language_aliases_and_regions() {
        assert_eq!(normalize_language("English"), Some("en".into()));
        assert_eq!(normalize_language("  SPA "), Some("es".into()));
        assert_eq!(normalize_language("es-CL"), Some("es".into()));
        assert_eq!(normalize_language("zh_Hans"), Some("zh".into()));
        assert_eq!(normalize_language("deu"), Some("de".into()));
        assert_eq!(normalize_language("fr"), Some("fr".into()));
        assert_eq!(normalize_language("auto"), None);
        assert_eq!(normalize_language(""), None);
        assert_eq!(normalize_language("klingon"), None);
    }

    #[test]
    fn joins_punctuation_without_space() {
        let words = vec![
            word("Hello", 0.0, 0.4, false),
            word("world", 0.45, 0.8, false),
            word("!", 0.8, 0.8, true),
            word("'s", 0.9, 1.0, true),
        ];
        assert_eq!(join_words(&words), "Hello world!'s");
        assert!(word_join(Some("Hello"), ","));
        assert!(word_join(Some("("), "Hi"));
        assert!(!word_join(Some("Hello"), "world"));
    }

    #[test]
    fn maps_timed_tokens_and_whisper_subwords() {
        let tokens = vec![
            ("Hello".to_string(), 0.0, 0.4),
            ("world".to_string(), 0.5, 0.9),
            ("!".to_string(), 0.9, 0.9),
        ];
        let words = timed_tokens_to_words(&tokens);
        assert_eq!(words.len(), 3);
        assert_eq!(join_words(&words), "Hello world!");
        let whisper = words_from_whisper_tokens(&[
            (" Hello".to_string(), 0.0, 0.2),
            (" wor".to_string(), 0.2, 0.35),
            ("ld".to_string(), 0.35, 0.5),
            (" !".to_string(), 0.5, 0.5),
        ]);
        assert_eq!(whisper.len(), 3);
        assert_eq!(whisper[1].text, "world");
        assert_eq!(join_words(&whisper), "Hello world!");
    }

    #[test]
    fn groups_segments_on_punctuation_and_pause() {
        let words = vec![
            word("Hello", 0.0, 0.4, false),
            word("world", 0.45, 0.8, false),
            word("!", 0.8, 0.8, true),
            word("Next", 2.0, 2.3, false),
            word("line", 2.4, 2.8, false),
        ];
        let segments = segments_from_words(&words, 3.0, "");
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].text, "Hello world!");
        assert_eq!(segments[0].start, 0.0);
        assert_eq!(segments[0].end, 0.8);
        assert_eq!(segments[1].text, "Next line");
        assert_eq!(segments[1].words.len(), 2);
    }

    #[test]
    fn falls_back_to_interpolated_segment() {
        let segments = segments_from_words(&[], 4.0, "Hello world");
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].text, "Hello world");
        assert_eq!(segments[0].end, 4.0);
        assert_eq!(segments[0].words.len(), 2);
        assert_eq!(join_words(&segments[0].words), "Hello world");
        let words = interpolate_words("a bb", 1.0, 3.0);
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].start, 1.0);
        assert_eq!(words[1].end, 3.0);
    }
}
