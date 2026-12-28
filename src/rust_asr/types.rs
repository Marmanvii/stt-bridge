//! Shared data types for the native Rust ASR backend.

#[derive(Clone, Debug, Default)]
pub struct TranscriptWord {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub join: bool,
}

#[derive(Clone, Debug, Default)]
pub struct TranscriptSegment {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub words: Vec<TranscriptWord>,
    pub speaker: Option<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct TranscriptChannel {
    pub transcript: String,
    pub language: String,
    pub words: Vec<TranscriptWord>,
    pub segments: Vec<TranscriptSegment>,
    pub notes: Vec<String>,
    pub duration: f64,
}

#[derive(Clone, Debug)]
pub struct Capabilities {
    pub language: bool,
    pub transcript_mode: bool,
    pub word_timestamps: bool,
    pub hotwords: bool,
    pub segments: bool,
    pub diarize: bool,
}

impl Default for Capabilities {
    fn default() -> Self {
        Self {
            language: true,
            transcript_mode: false,
            word_timestamps: true,
            hotwords: false,
            segments: true,
            diarize: true,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct RequestOptions {
    pub language: Option<String>,
    pub transcript_mode: String,
    pub hotwords: Vec<String>,
    pub diarize: bool,
}
