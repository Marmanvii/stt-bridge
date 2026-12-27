//! Loopback HTTP server exposing the native TinyASR engine with the
//! Deepgram-compatible and OpenAI-compatible batch routes used by STT Bridge.

use super::audio;
use super::engine::{Engine, TranscriptChannel};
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

/// A running native TinyASR server. Dropping or calling `stop` joins the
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
            .name("tinyasr-server".to_string())
            .spawn(move || {
                let mut runtime = Runtime::new(config, entry);
                runtime.serve(server, thread_stop);
            })
            .context("could not start the TinyASR server thread")?;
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
                eprintln!("released TinyASR weights (idle)");
            }
            match server.recv_timeout(Duration::from_millis(200)) {
                Ok(Some(request)) => self.handle(request),
                Ok(None) => {}
                Err(err) => {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    eprintln!("tinyasr server error: {err}");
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
            json!({
                "language": true,
                "transcript_mode": false,
                "word_timestamps": true,
                "hotwords": false,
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
            "backend": "tinyasr",
            "device": "cpu",
            "capabilities": capabilities,
        })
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
        let mut notes = request_notes(
            form.flag("diarize"),
            form.fields.get("transcript_mode").map(String::as_str),
            form.fields
                .get("hotwords")
                .map(String::as_str)
                .unwrap_or(""),
            form.fields.get("prompt").map(String::as_str).unwrap_or(""),
        );
        if wav.channels.len() > 1 {
            notes.push(format!("stereo input: channel 0 of {}", wav.channels.len()));
        }
        let pcm = wav.channels[0].clone();
        let duration = wav.duration();
        let language = form.fields.get("language").map(String::as_str);
        let channel = match self.engine.transcribe(&pcm, duration, language) {
            Ok(channel) => channel,
            Err(message) => {
                openai_error(request, 500, &message);
                return;
            }
        };
        notes.extend(channel.notes.iter().cloned());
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
        let language = if query
            .get("detect_language")
            .map(|value| truthy(value))
            .unwrap_or(false)
        {
            None
        } else {
            query
                .get("language")
                .or_else(|| query.get("language_code"))
                .map(String::as_str)
        };
        let mut notes = request_notes(
            query
                .get("diarize")
                .map(|value| truthy(value))
                .unwrap_or(false),
            None,
            query.get("hotwords").map(String::as_str).unwrap_or(""),
            "",
        );
        let mut output_channels = Vec::new();
        let mut duration = 0.0f64;
        for pcm in channels {
            let channel_duration = pcm.len() as f64 / audio::SAMPLE_RATE as f64;
            duration = duration.max(channel_duration);
            let channel = match self.engine.transcribe(&pcm, channel_duration, language) {
                Ok(channel) => channel,
                Err(message) => {
                    deepgram_error(request, 500, "transcription_failed", &message);
                    return;
                }
            };
            notes.extend(channel.notes.iter().cloned());
            output_channels.push(deepgram_channel(&channel));
        }
        let value = json!({
            "metadata": {
                "channels": output_channels.len(),
                "duration": duration,
                "models": [self.config.model.as_str()],
                "model_info": {"name": self.config.model.as_str()},
            },
            "results": {"channels": output_channels},
        });
        reply_json_with_notes(request, 200, &value, &notes);
    }
}

fn reply_openai(request: Request, channel: &TranscriptChannel, form: &Form, notes: &[String]) {
    let format = form
        .fields
        .get("response_format")
        .map(|value| value.trim().to_ascii_lowercase())
        .unwrap_or_default();
    if format == "text" {
        reply(
            request,
            200,
            "text/plain; charset=utf-8",
            channel.transcript.clone().into_bytes(),
            notes,
        );
        return;
    }
    let segments: Vec<Value> = channel
        .segments
        .iter()
        .enumerate()
        .map(|(index, segment)| {
            json!({
                "id": index,
                "start": segment.start,
                "end": segment.end,
                "text": segment.text.as_str(),
                "words": segment.words.iter().map(|word| json!({
                    "word": word.text.as_str(),
                    "start": word.start,
                    "end": word.end,
                })).collect::<Vec<_>>(),
            })
        })
        .collect();
    if (format.is_empty() || format == "json") && segments.is_empty() {
        let value = json!({"text": channel.transcript.as_str()});
        reply_json_with_notes(request, 200, &value, notes);
        return;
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
    reply_json_with_notes(request, 200, &value, notes);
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

fn request_notes(
    diarize: bool,
    transcript_mode: Option<&str>,
    hotwords: &str,
    prompt: &str,
) -> Vec<String> {
    let mut notes = Vec::new();
    if diarize {
        notes.push("model has no speaker diarization".to_string());
    }
    if transcript_mode.is_some_and(|mode| mode.trim().eq_ignore_ascii_case("verbatim")) {
        notes.push("verbatim requested; TinyASR always returns punctuated text".to_string());
    }
    if !hotwords.trim().is_empty() || !prompt.trim().is_empty() {
        notes.push("hotwords ignored; model has no vocabulary bias".to_string());
    }
    notes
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
    use super::{parse_multipart, parse_query};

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
}
