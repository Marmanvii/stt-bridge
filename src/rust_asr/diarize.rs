//! Shared Sortformer speaker diarization and speaker-turn merging.

use super::engine::join_words;
use super::types::{TranscriptChannel, TranscriptSegment, TranscriptWord};
use parakeet_rs::sortformer::{DiarizationConfig, Sortformer};
use std::path::Path;

const SAMPLE_RATE: f64 = 16_000.0;

pub struct Diarizer {
    model: Sortformer,
}

impl Diarizer {
    pub fn load(path: &Path) -> Result<Self, String> {
        let model = Sortformer::with_config(
            path,
            Some(super::ort_execution_config()?),
            DiarizationConfig::default(),
        )
        .map_err(|err| format!("could not load diarizer: {err}"))?;
        Ok(Self { model })
    }

    pub fn ranges(&mut self, pcm: &[f32]) -> Result<Vec<(f64, f64, usize)>, String> {
        let segments = self
            .model
            .diarize(pcm.to_vec(), 16_000, 1)
            .map_err(|err| format!("diarization failed: {err}"))?;
        Ok(segments
            .into_iter()
            .map(|segment| {
                (
                    segment.start as f64 / SAMPLE_RATE,
                    segment.end as f64 / SAMPLE_RATE,
                    segment.speaker_id,
                )
            })
            .collect())
    }
}

pub fn diarize_ranges(pcm: &[f32], path: &Path) -> Result<Vec<(f64, f64, usize)>, String> {
    Diarizer::load(path)?.ranges(pcm)
}

pub fn word_speaker(start: f64, end: f64, ranges: &[(f64, f64, usize)]) -> usize {
    let mut best_speaker = 0;
    let mut best_overlap = 0.0;
    for &(left, right, speaker) in ranges {
        let overlap = end.min(right) - start.max(left);
        if overlap > best_overlap {
            best_overlap = overlap;
            best_speaker = speaker;
        }
    }
    if best_overlap > 0.0 {
        return best_speaker;
    }
    let midpoint = (start + end) / 2.0;
    ranges
        .iter()
        .min_by(|a, b| {
            ((a.0 + a.1) / 2.0 - midpoint)
                .abs()
                .total_cmp(&((b.0 + b.1) / 2.0 - midpoint).abs())
        })
        .map(|&(_, _, speaker)| speaker)
        .unwrap_or(best_speaker)
}

pub fn apply_diarization(channel: &mut TranscriptChannel, ranges: &[(f64, f64, usize)]) {
    if ranges.is_empty() {
        return;
    }
    let mut segments = Vec::new();
    for segment in &channel.segments {
        if segment.words.is_empty() {
            let mut updated = segment.clone();
            updated.speaker = Some(word_speaker(segment.start, segment.end, ranges));
            segments.push(updated);
            continue;
        }
        let mut groups: Vec<(usize, Vec<TranscriptWord>)> = Vec::new();
        for word in &segment.words {
            let speaker = word_speaker(word.start, word.end, ranges);
            if let Some(last) = groups.last_mut() {
                if last.0 == speaker {
                    last.1.push(word.clone());
                    continue;
                }
            }
            groups.push((speaker, vec![word.clone()]));
        }
        for (speaker, words) in groups {
            let text = join_words(&words);
            if text.is_empty() {
                continue;
            }
            let start = words
                .first()
                .map(|word| word.start)
                .unwrap_or(segment.start);
            let end = words.last().map(|word| word.end).unwrap_or(segment.end);
            segments.push(TranscriptSegment {
                text,
                start,
                end,
                words,
                speaker: Some(speaker),
            });
        }
    }
    channel.segments = segments;
    channel.words = channel
        .segments
        .iter()
        .flat_map(|segment| segment.words.iter().cloned())
        .collect();
}

#[cfg(test)]
mod tests {
    use super::{apply_diarization, word_speaker};
    use crate::rust_asr::types::{TranscriptChannel, TranscriptSegment, TranscriptWord};

    fn word(text: &str, start: f64, end: f64, join: bool) -> TranscriptWord {
        TranscriptWord {
            text: text.into(),
            start,
            end,
            join,
        }
    }

    #[test]
    fn picks_speaker_by_overlap() {
        let ranges = [(0.0, 2.0, 0), (2.0, 4.0, 1), (4.0, 6.0, 2)];
        assert_eq!(word_speaker(0.5, 1.0, &ranges), 0);
        assert_eq!(word_speaker(1.7, 2.5, &ranges), 1);
        assert_eq!(word_speaker(4.5, 5.0, &ranges), 2);
        assert_eq!(word_speaker(6.5, 7.0, &ranges), 2);
    }

    #[test]
    fn splits_segments_by_speaker_and_rebuilds_words() {
        let mut channel = TranscriptChannel {
            transcript: "Hello world again".into(),
            segments: vec![TranscriptSegment {
                text: "Hello world again".into(),
                start: 0.0,
                end: 3.0,
                words: vec![
                    word("Hello", 0.0, 0.5, false),
                    word("world", 0.6, 1.2, false),
                    word("again", 2.0, 2.6, false),
                ],
                speaker: None,
            }],
            ..TranscriptChannel::default()
        };
        apply_diarization(&mut channel, &[(0.0, 1.5, 1), (1.5, 3.0, 0)]);
        assert_eq!(channel.segments.len(), 2);
        assert_eq!(channel.segments[0].text, "Hello world");
        assert_eq!(channel.segments[0].speaker, Some(1));
        assert_eq!(channel.segments[1].text, "again");
        assert_eq!(channel.segments[1].speaker, Some(0));
        assert_eq!(channel.words.len(), 3);
        assert_eq!(channel.words[0].text, "Hello");
        assert_eq!(channel.words[2].text, "again");
    }

    #[test]
    fn assigns_speaker_to_segment_without_words() {
        let mut channel = TranscriptChannel {
            segments: vec![TranscriptSegment {
                text: "hello".into(),
                start: 2.2,
                end: 2.8,
                words: Vec::new(),
                speaker: None,
            }],
            ..TranscriptChannel::default()
        };
        apply_diarization(&mut channel, &[(0.0, 2.0, 0), (2.0, 4.0, 3)]);
        assert_eq!(channel.segments.len(), 1);
        assert_eq!(channel.segments[0].speaker, Some(3));
    }
}
