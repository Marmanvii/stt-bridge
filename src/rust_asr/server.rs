//! Loopback HTTP server exposing the native Rust ASR engine with the
//! Deepgram-compatible and OpenAI-compatible batch routes used by STT Bridge.

use super::audio;
use super::engine::Engine;
use super::types::{Capabilities, RequestOptions, TranscriptChannel};
use crate::config::{Config, ModelEntry};
use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;
use tiny_http::{Header, Request, Response, Server};

const MAX_BODY: usize = 512 * 1024 * 1024;

/// A running native Rust ASR server. Dropping or calling `stop` joins the
/// listener thread and releases the port.
pub struct RunningServer {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl RunningServer {
    pub fn start(config: Config, entry: ModelEntry) -> Result<Self> {
        let addr = format!("127.0.0.1:{}", config.port);
        let server = Server::http(addr.as_str())
            .map_err(|err| anyhow!("could not listen on {addr}: {err}"))?;
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = stop.clone();
        let handle = std::thread::Builder::new()
            .name("rust-asr-server".to_string())
            .spawn(move || {
                let mut runtime = Runtime::new(config, entry);
                runtime.serve(server, thread_stop);
            })
            .context("could not start the Rust ASR server thread")?;
        Ok(Self {
            stop,
            handle: Some(handle),
        })
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        self.stop();
    }
}

struct Runtime {
    config: Config,
    engine: Engine,
}

impl Runtime {
    fn new(config: Config, entry: ModelEntry) -> Self {
        Self {
            engine: Engine::new(entry, config.clone()),
            config,
        }
    }

    fn serve(&mut self, server: Server, stop: Arc<AtomicBool>) {
        loop {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            if self.engine.unload_if_idle() {
                eprintln!("released Rust ASR weights (idle)");
            }
            match server.recv_timeout(Duration::from_millis(200)) {
                Ok(Some(request)) => self.handle(request),
                Ok(None) => {}
                Err(err) => {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    eprintln!("rust-asr server error: {err}");
                }
            }
        }
    }

    fn handle(&mut self, request: Request) {
        let url = request.url().to_string();
        let (path, query) = match url.split_once('?') {
            Some((path, query)) => (path.to_string(), parse_query(query)),
            None => (url, HashMap::new()),
        };
        let method = request.method().as_str().to_string();
        let route = (method.as_str(), path.as_str());
        match route {
            ("GET", "/") | ("GET", "/v1") | ("GET", "/v1/") => {
                let value = json!({
                    "status": "ok",
                    "model": self.config.model.as_str(),
                    "loaded": self.engine.loaded(),
                });
                reply_json(request, 200, &value);
            }
            ("GET", "/health") => {
                let value = self.health_value();
                reply_json(request, 200, &value);
            }
            ("GET", "/v1/models") | ("GET", "/models") => {
                let value = json!({
                    "object": "list",
                    "data": [{"id": self.config.model.as_str(), "object": "model"}],
                });
                reply_json(request, 200, &value);
            }
            ("GET", _) if path.starts_with("/v1/models/") => {
                let requested = path.trim_start_matches("/v1/models/");
                if requested == self.config.model {
                    let value = json!({"id": self.config.model.as_str(), "object": "model"});
                    reply_json(request, 200, &value);
                } else {
                    let message = format!("unknown model: {requested}");
                    reply_json(request, 404, &json!({"error": {"message": message}}));
                }
            }
            ("POST", "/v1/audio/transcriptions") | ("POST", "/audio/transcriptions") => {
                self.openai_transcriptions(request);
            }
            ("POST", "/v1/listen") | ("POST", "/listen") => {
                self.deepgram_listen(request, &query);
            }
            ("POST", _) if path.ends_with("/listen") => {
                self.deepgram_listen(request, &query);
            }
            ("POST", _) if path.ends_with("/audio/transcriptions") => {
                self.openai_transcriptions(request);
            }
            ("POST", _) => {
                let message = format!("no handler for {path}");
                reply_json(request, 404, &json!({"error": {"message": message}}));
            }
            _ => {
                let message = format!("no handler for {path}");
                reply_json(request, 404, &json!({"error": {"message": message}}));
            }
        }
    }

    fn health_value(&self) -> Value {
        let mut apis = Vec::new();
        if self.config.api.deepgram {
            apis.push("deepgram");
        }
        if self.config.api.openai {
            apis.push("openai");
        }
        let capabilities = if self.engine.loaded() {
            let caps = self.engine.capabilities();
            json!({
                "language": caps.language,
                "transcript_mode": caps.transcript_mode,
                "word_timestamps": caps.word_timestamps,
                "hotwords": caps.hotwords,
                "segments": caps.segments,
                "diarize": caps.diarize,
            })
        } else {
            Value::Null
        };
        json!({
            "status": "ok",
            "model": self.config.model.as_str(),
            "loaded": self.engine.loaded(),
            "idle_secs": self.engine.idle_secs(),
            "idle_unload_secs": self.config.idle_secs,
            "apis": apis,
            "warm": self.config.warm.mode.as_str(),
            "backend": "rust",
            "device": "cpu",
            "capabilities": capabilities,
        })
    }

    fn options_from_form(&self, form: &Form) -> RequestOptions {
        let language = language_value(
            form.fields.get("language").map(String::as_str),
            &self.config.language,
        );
        let transcript_mode = transcript_mode_value(
            form.fields.get("transcript_mode").map(String::as_str),
            &self.config.transcript_mode,
        );
        let hotwords = hotwords_from(&[
            form.fields
                .get("hotwords")
                .map(String::as_str)
                .unwrap_or(""),
            form.fields.get("prompt").map(String::as_str).unwrap_or(""),
        ]);
        RequestOptions {
            language,
            transcript_mode,
            hotwords,
            diarize: form.flag("diarize"),
        }
    }

    fn options_from_query(&self, query: &HashMap<String, String>) -> RequestOptions {
        let language = if query
            .get("detect_language")
            .map(|value| truthy(value))
            .unwrap_or(false)
        {
            None
        } else {
            let requested = query
                .get("language")
                .or_else(|| query.get("language_code"))
                .map(String::as_str);
            language_value(requested, &self.config.language)
        };
        let mode_override = if query
            .get("filler_words")
            .map(|value| truthy(value))
            .unwrap_or(false)
        {
            Some("verbatim")
        } else {
            query.get("transcript_mode").map(String::as_str)
        };
        let transcript_mode = transcript_mode_value(mode_override, &self.config.transcript_mode);
        let hotwords = hotwords_from(&[
            query.get("hotwords").map(String::as_str).unwrap_or(""),
            query.get("keywords").map(String::as_str).unwrap_or(""),
            query.get("keyterm").map(String::as_str).unwrap_or(""),
        ]);
        let diarize = query
            .get("diarize")
            .map(|value| truthy(value))
            .unwrap_or(false);
        RequestOptions {
            language,
            transcript_mode,
            hotwords,
            diarize,
        }
    }

    fn openai_transcriptions(&mut self, mut request: Request) {
        if !self.config.api.openai {
            let value = json!({
                "error": {
                    "message": "the openai API flavor is disabled in settings",
                    "enabled": ["deepgram"],
                }
            });
            reply_json(request, 404, &value);
            return;
        }
        let content_type = request_header(&request, "content-type").unwrap_or_default();
        let body = match read_body(&mut request) {
            Ok(body) => body,
            Err(message) => {
                openai_error(request, 413, &message);
                return;
            }
        };
        let form = match parse_multipart(&content_type, &body) {
            Ok(form) => form,
            Err(message) => {
                openai_error(request, 400, &message);
                return;
            }
        };
        let Some(file) = form.file.as_deref() else {
            openai_error(request, 400, "missing 'file' field");
            return;
        };
        let wav = match audio::decode_wav(file) {
            Ok(wav) => wav,
            Err(message) => {
                openai_error(request, 400, &message);
                return;
            }
        };
        let options = self.options_from_form(&form);
        let caps = self.engine.capabilities();
        let prompt = form.fields.get("prompt").map(String::as_str).unwrap_or("");
        let mut notes = request_notes(&caps, &options, prompt);
        if wav.channels.len() > 1 {
            notes.push(format!("stereo input: channel 0 of {}", wav.channels.len()));
        }
        let pcm = wav.channels[0].clone();
        let duration = wav.duration();
        let channel = match self.engine.transcribe(&pcm, duration, &options) {
            Ok(channel) => channel,
            Err(message) => {
                openai_error(request, 500, &message);
                return;
            }
        };
        extend_notes(&mut notes, &channel.notes);
        reply_openai(request, &channel, &form, &notes);
    }

    fn deepgram_listen(&mut self, mut request: Request, query: &HashMap<String, String>) {
        if !self.config.api.deepgram {
            let value = json!({
                "err_code": "disabled",
                "err_msg": "the deepgram API flavor is disabled in settings",
            });
            reply_json(request, 404, &value);
            return;
        }
        let body = match read_body(&mut request) {
            Ok(body) => body,
            Err(message) => {
                deepgram_error(request, 413, "too_large", &message);
                return;
            }
        };
        let channels = match audio::channels_16k(&body) {
            Ok(channels) => channels,
            Err(message) => {
                deepgram_error(request, 400, "bad_request", &message);
                return;
            }
        };
        let options = self.options_from_query(query);
        let caps = self.engine.capabilities();
        let mut notes = request_notes(&caps, &options, "");
        let mut transcripts = Vec::new();
        let mut duration = 0.0f64;
        for pcm in channels {
            let channel_duration = pcm.len() as f64 / audio::SAMPLE_RATE as f64;
            duration = duration.max(channel_duration);
            let channel = match self.engine.transcribe(&pcm, channel_duration, &options) {
                Ok(channel) => channel,
                Err(message) => {
                    deepgram_error(request, 500, "transcription_failed", &message);
                    return;
                }
            };
            extend_notes(&mut notes, &channel.notes);
            transcripts.push(channel);
        }
        let value = deepgram_payload(&transcripts, duration, &self.config.model);
        reply_json_with_notes(request, 200, &value, &notes);
    }
}

fn language_value(requested: Option<&str>, configured: &str) -> Option<String> {
    let configured = configured.trim();
    let value = requested.or_else(|| (!configured.is_empty()).then_some(configured))?;
    let value = value.trim();
    if value.is_empty() || value.eq_ignore_ascii_case("auto") {
        None
    } else {
        Some(value.to_string())
    }
}

fn transcript_mode_value(requested: Option<&str>, configured: &str) -> String {
    let value = requested
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| configured.trim().to_ascii_lowercase());
    if value == "verbatim" {
        "verbatim".to_string()
    } else {
        "clean".to_string()
    }
}

fn hotwords_from(values: &[&str]) -> Vec<String> {
    let mut words: Vec<String> = Vec::new();
    for value in values {
        if value.trim().is_empty() {
            continue;
        }
        for token in value.split([',', ';', '\n', '\r']) {
            let token = token.trim();
            if !token.is_empty() && !words.iter().any(|seen| seen == token) {
                words.push(token.to_string());
            }
        }
    }
    words.truncate(200);
    words
}

fn request_notes(caps: &Capabilities, options: &RequestOptions, prompt: &str) -> Vec<String> {
    let mut notes = Vec::new();
    if options.diarize && !caps.diarize {
        notes.push("model has no speaker diarization".to_string());
    }
    if options.transcript_mode == "verbatim" && !caps.transcript_mode {
        notes.push("verbatim requested; model has no transcript_mode (fillers kept)".to_string());
    }
    if let Some(language) = options.language.as_deref() {
        if !caps.language {
            notes.push(format!("language {language} ignored; model detects it"));
        }
    }
    if (!options.hotwords.is_empty() || !prompt.trim().is_empty()) && !caps.hotwords {
        notes.push("hotwords ignored; model has no vocabulary bias".to_string());
    }
    notes
}

fn extend_notes(notes: &mut Vec<String>, extra: &[String]) {
    for note in extra {
        if !notes.iter().any(|existing| existing == note) {
            notes.push(note.clone());
        }
    }
}

fn deepgram_payload(channels: &[TranscriptChannel], duration: f64, model: &str) -> Value {
    let output_channels: Vec<Value> = channels.iter().map(deepgram_channel).collect();
    json!({
        "metadata": {
            "channels": output_channels.len(),
            "duration": duration,
            "models": [model],
            "model_info": {"name": model},
        },
        "results": {"channels": output_channels},
    })
}

fn reply_openai(request: Request, channel: &TranscriptChannel, form: &Form, notes: &[String]) {
    let format = form
        .fields
        .get("response_format")
        .map(|value| value.trim().to_ascii_lowercase())
        .unwrap_or_default();
    let (content_type, body) = openai_payload(channel, &format);
    reply(request, 200, content_type, body, notes);
}

fn openai_payload(channel: &TranscriptChannel, format: &str) -> (&'static str, Vec<u8>) {
    if format == "text" {
        return (
            "text/plain; charset=utf-8",
            channel.transcript.clone().into_bytes(),
        );
    }
    let segments: Vec<Value> = channel
        .segments
        .iter()
        .enumerate()
        .map(|(index, segment)| {
            let mut item = json!({
                "id": index,
                "start": segment.start,
                "end": segment.end,
                "text": segment.text.as_str(),
                "words": segment.words.iter().map(|word| json!({
                    "word": word.text.as_str(),
                    "start": word.start,
                    "end": word.end,
                })).collect::<Vec<_>>(),
            });
            if let Some(speaker) = segment.speaker {
                item["speaker"] = json!(speaker);
            }
            item
        })
        .collect();
    if (format.is_empty() || format == "json") && segments.is_empty() {
        let value = json!({"text": channel.transcript.as_str()});
        let body = serde_json::to_vec(&value).unwrap_or_else(|_| b"{}".to_vec());
        return ("application/json", body);
    }
    let words: Vec<Value> = channel
        .words
        .iter()
        .map(|word| json!({"word": word.text.as_str(), "start": word.start, "end": word.end}))
        .collect();
    let value = json!({
        "task": "transcribe",
        "language": channel.language.as_str(),
        "text": channel.transcript.as_str(),
        "segments": segments,
        "words": words,
    });
    let body = serde_json::to_vec(&value).unwrap_or_else(|_| b"{}".to_vec());
    ("application/json", body)
}

fn deepgram_channel(channel: &TranscriptChannel) -> Value {
    let words: Vec<Value> = channel
        .words
        .iter()
        .map(|word| {
            json!({
                "word": word.text.as_str(),
                "punctuated_word": word.text.as_str(),
                "start": word.start,
                "end": word.end,
                "confidence": 1.0,
            })
        })
        .collect();
    json!({
        "alternatives": [{
            "transcript": channel.transcript.as_str(),
            "confidence": 1.0,
            "words": words,
        }],
        "detected_language": channel.language.as_str(),
        "language_confidence": 1.0,
    })
}

#[derive(Default)]
struct Form {
    fields: HashMap<String, String>,
    file: Option<Vec<u8>>,
}

impl Form {
    fn flag(&self, name: &str) -> bool {
        self.fields
            .get(name)
            .map(|value| truthy(value))
            .unwrap_or(false)
    }
}

fn truthy(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn request_header(request: &Request, name: &str) -> Option<String> {
    request
        .headers()
        .iter()
        .find(|header| header.field.as_str().as_str().eq_ignore_ascii_case(name))
        .map(|header| header.value.as_str().to_string())
}

fn read_body(request: &mut Request) -> Result<Vec<u8>, String> {
    let mut body = Vec::new();
    request
        .as_reader()
        .take((MAX_BODY + 1) as u64)
        .read_to_end(&mut body)
        .map_err(|err| format!("could not read request body: {err}"))?;
    if body.len() > MAX_BODY {
        return Err("audio exceeds 512 MB".to_string());
    }
    Ok(body)
}

fn parse_query(query: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
        out.insert(percent_decode(key), percent_decode(value));
    }
    out
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        match bytes[index] {
            b'+' => out.push(b' '),
            b'%' if index + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[index + 1..index + 3]).ok();
                if let Some(value) = hex.and_then(|hex| u8::from_str_radix(hex, 16).ok()) {
                    out.push(value);
                    index += 3;
                    continue;
                }
                out.push(bytes[index]);
            }
            byte => out.push(byte),
        }
        index += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn parse_multipart(content_type: &str, body: &[u8]) -> Result<Form, String> {
    let boundary = content_type
        .split(';')
        .find_map(|part| {
            let part = part.trim();
            part.strip_prefix("boundary=")
                .map(|value| value.trim_matches('"').to_string())
        })
        .filter(|boundary| !boundary.is_empty())
        .ok_or_else(|| "missing multipart boundary".to_string())?;
    let delimiter = format!("--{boundary}");
    let delimiter_bytes = delimiter.as_bytes();
    let mut form = Form::default();
    let mut cursor = 0usize;

    while let Some(rel) = find_bytes(&body[cursor..], delimiter_bytes) {
        let after = cursor + rel + delimiter_bytes.len();
        if body.get(after..after + 2) == Some(&b"--"[..]) {
            return Ok(form);
        }
        let mut part_start = after;
        if body.get(part_start..part_start + 2) == Some(&b"\r\n"[..]) {
            part_start += 2;
        } else if body.get(part_start..part_start + 1) == Some(&b"\n"[..]) {
            part_start += 1;
        } else {
            return Err("malformed multipart boundary".to_string());
        }
        let Some(headers_end) = find_bytes(&body[part_start..], b"\r\n\r\n") else {
            return Err("malformed multipart headers".to_string());
        };
        let data_start = part_start + headers_end + 4;
        let closing = format!("\r\n{delimiter}");
        let Some(next) = find_bytes(&body[data_start..], closing.as_bytes()) else {
            return Err("malformed multipart part".to_string());
        };
        let data_end = data_start + next;
        let headers = String::from_utf8_lossy(&body[part_start..part_start + headers_end]);
        if let Some(name) = disposition_param(&headers, "name") {
            if name == "file" {
                form.file = Some(body[data_start..data_end].to_vec());
            } else {
                let value = String::from_utf8_lossy(&body[data_start..data_end])
                    .trim()
                    .to_string();
                form.fields.insert(name, value);
            }
        }
        cursor = data_end + 2;
    }
    Err("multipart body has no closing boundary".to_string())
}

fn disposition_param(headers: &str, key: &str) -> Option<String> {
    let needle = format!("{key}=\"");
    for line in headers.lines() {
        if !line
            .to_ascii_lowercase()
            .starts_with("content-disposition:")
        {
            continue;
        }
        let start = line.find(&needle)? + needle.len();
        let rest = &line[start..];
        let end = rest.find('"')?;
        return Some(rest[..end].to_string());
    }
    None
}

fn reply_json(request: Request, status: u16, value: &Value) {
    reply_json_with_notes(request, status, value, &[]);
}

fn reply_json_with_notes(request: Request, status: u16, value: &Value, notes: &[String]) {
    let body = serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec());
    reply(request, status, "application/json", body, notes);
}

fn reply(request: Request, status: u16, content_type: &str, body: Vec<u8>, notes: &[String]) {
    let mut response = Response::from_data(body).with_status_code(status);
    if let Ok(header) = Header::from_bytes(&b"Content-Type"[..], content_type.as_bytes()) {
        response = response.with_header(header);
    }
    let notes_header = if notes.is_empty() {
        None
    } else {
        Header::from_bytes(&b"x-stt-bridge-notes"[..], notes.join("; ").as_bytes()).ok()
    };
    if let Some(header) = notes_header {
        response = response.with_header(header);
    }
    let _ = request.respond(response);
}

fn openai_error(request: Request, status: u16, message: &str) {
    let value = json!({"error": {"message": message}});
    reply_json(request, status, &value);
}

fn deepgram_error(request: Request, status: u16, code: &str, message: &str) {
    let value = json!({"err_code": code, "err_msg": message});
    reply_json(request, status, &value);
}

#[cfg(test)]
mod tests {
    use super::{
        deepgram_payload, hotwords_from, openai_payload, parse_multipart, parse_query,
        request_notes, Capabilities, RequestOptions, TranscriptChannel,
    };
    use crate::rust_asr::types::{TranscriptSegment, TranscriptWord};

    #[test]
    fn parses_tence_multipart_body() {
        let boundary = "----tenca-boundary";
        let audio = b"RIFFfakewav";
        let mut body = Vec::new();
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(audio);
        for (name, value) in [("model", "tenca"), ("diarize", "1"), ("session", "abc")] {
            body.extend_from_slice(
                format!(
                    "\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}"
                )
                .as_bytes(),
            );
        }
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        let form =
            parse_multipart("multipart/form-data; boundary=----tenca-boundary", &body).unwrap();
        assert_eq!(form.file.as_deref(), Some(audio.as_slice()));
        assert_eq!(form.fields.get("model").map(String::as_str), Some("tenca"));
        assert!(form.flag("diarize"));
        assert_eq!(form.fields.get("session").map(String::as_str), Some("abc"));
    }

    #[test]
    fn parses_query_values() {
        let query = parse_query("language=es&detect_language=true&text=a%20b");
        assert_eq!(query.get("language").map(String::as_str), Some("es"));
        assert_eq!(query.get("text").map(String::as_str), Some("a b"));
    }

    #[test]
    fn parses_hotwords_from_query_and_csv() {
        assert_eq!(
            hotwords_from(&["PARAKEET, Cohere\n  whisper ; parakeet", ""]),
            vec!["PARAKEET", "Cohere", "whisper", "parakeet"]
        );
    }

    #[test]
    fn notes_report_unsupported_options() {
        let caps = Capabilities {
            language: false,
            transcript_mode: false,
            hotwords: false,
            diarize: false,
            ..Capabilities::default()
        };
        let options = RequestOptions {
            language: Some("es".to_string()),
            transcript_mode: "verbatim".to_string(),
            hotwords: vec!["Cohere".to_string()],
            diarize: true,
        };
        let notes = request_notes(&caps, &options, "");
        assert_eq!(notes.len(), 4);
        assert!(notes.iter().any(|note| note.contains("diarization")));
        assert!(notes.iter().any(|note| note.contains("verbatim")));
        assert!(notes.iter().any(|note| note.contains("language es")));
        assert!(notes.iter().any(|note| note.contains("hotwords")));
        let all = Capabilities {
            language: true,
            transcript_mode: true,
            word_timestamps: true,
            hotwords: true,
            segments: true,
            diarize: true,
        };
        assert!(request_notes(&all, &options, "").is_empty());
    }

    #[test]
    fn includes_speaker_only_when_present() {
        let channel = TranscriptChannel {
            transcript: "Hello world".to_string(),
            language: "en".to_string(),
            words: vec![
                TranscriptWord {
                    text: "Hello".to_string(),
                    start: 0.0,
                    end: 0.4,
                    join: false,
                },
                TranscriptWord {
                    text: "world".to_string(),
                    start: 0.4,
                    end: 0.8,
                    join: false,
                },
            ],
            segments: vec![
                TranscriptSegment {
                    text: "Hello".to_string(),
                    start: 0.0,
                    end: 0.4,
                    words: vec![],
                    speaker: Some(0),
                },
                TranscriptSegment {
                    text: "world".to_string(),
                    start: 0.4,
                    end: 0.8,
                    words: vec![],
                    speaker: None,
                },
            ],
            notes: vec![],
            duration: 0.8,
        };
        let (content_type, body) = openai_payload(&channel, "verbose_json");
        assert_eq!(content_type, "application/json");
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["segments"][0]["speaker"], 0);
        assert!(value["segments"][1].get("speaker").is_none());
        assert_eq!(value["words"].as_array().unwrap().len(), 2);

        let (_, body) = openai_payload(&channel, "json");
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["task"], "transcribe");
        assert_eq!(value["segments"].as_array().unwrap().len(), 2);

        let (_, body) = openai_payload(&channel, "text");
        assert_eq!(body, b"Hello world");

        let empty = TranscriptChannel {
            transcript: "Hello world".to_string(),
            ..TranscriptChannel::default()
        };
        let (_, body) = openai_payload(&empty, "json");
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value, serde_json::json!({"text": "Hello world"}));

        let payload = deepgram_payload(&[channel], 0.8, "CohereLabs/cohere-transcribe-2.0");
        assert_eq!(payload["metadata"]["channels"], 1);
        assert_eq!(
            payload["results"]["channels"][0]["alternatives"][0]["words"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
    }
}
