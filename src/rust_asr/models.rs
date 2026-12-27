//! Model storage, Hugging Face downloader and cache for the native Rust ASR backend.

use crate::config::{self, ModelEntry};
use anyhow::{anyhow, bail, Context, Result};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

const HF_HOST: &str = "https://huggingface.co";
const DIARIZER_REPO: &str = "altunenes/parakeet-rs";
const DIARIZER_FILE: &str = "nemotron-3-diarization/nemotron3_diar_v3.onnx";
const DIARIZER_NAME: &str = "nemotron3_diar_v3.onnx";
const DIARIZER_SHA256: &str = "c32d6056f1ca52bdd50a74e1e7c66d91e5147bc29f19ffa4c39cbe5452397d15";
const DIARIZER_SIZE: u64 = 402_167_515;

/// Registry entry for a Rust backend model id.
pub fn entry(id: &str) -> Option<ModelEntry> {
    config::registry()
        .into_iter()
        .find(|entry| entry.id == id && entry.backend == "rust")
}

/// Root directory for Rust backend model files.
pub fn model_dir() -> PathBuf {
    model_dir_in(&config::data_dir())
}

fn model_dir_in(root: &Path) -> PathBuf {
    root.join("models").join("rust")
}

/// Safe local file name for a repository path such as `cohere-transcribe-2.0/tokenizer.json`.
pub fn runtime_name(file: &str) -> Result<String, String> {
    let trimmed = file.trim();
    if trimmed.is_empty() || trimmed.contains('\\') || trimmed.contains('\0') {
        return Err(format!("unsafe Rust model path: {file}"));
    }
    if trimmed.split('/').any(|part| part == "..") {
        return Err(format!("unsafe Rust model path: {file}"));
    }
    let name = trimmed.rsplit('/').next().unwrap_or("");
    if name.is_empty() || name == "." || name == ".." {
        return Err(format!("unsafe Rust model path: {file}"));
    }
    Ok(name.to_string())
}

/// Runtime path used by callers that only have a repository file path.
pub fn runtime_path(file: &str) -> PathBuf {
    match runtime_name(file) {
        Ok(name) => model_dir_in(&config::data_dir()).join(name),
        Err(_) => model_dir_in(&config::data_dir()).join("invalid-model-path"),
    }
}

fn flatten_id(id: &str) -> String {
    let flattened = id
        .trim()
        .replace(['/', '\\'], "__")
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        .collect::<String>();
    if flattened.is_empty() || flattened == "." || flattened == ".." {
        "invalid-model-id".to_string()
    } else {
        flattened
    }
}

fn model_dir_for_in(root: &Path, id: &str) -> PathBuf {
    model_dir_in(root).join(flatten_id(id))
}

/// Directory holding the files for one Rust model.
pub fn model_dir_for(id: &str) -> PathBuf {
    model_dir_for_in(&config::data_dir(), id)
}

fn shared_diarizer_in(root: &Path) -> PathBuf {
    model_dir_in(root).join("shared").join(DIARIZER_NAME)
}

/// Shared Sortformer diarization ONNX file used by every Rust model.
pub fn shared_diarizer_path() -> PathBuf {
    shared_diarizer_in(&config::data_dir())
}

fn is_nonempty_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.len() > 0)
}

/// Whether all files for `entry` and the shared diarizer are cached.
pub fn is_cached(entry: &ModelEntry) -> bool {
    is_cached_in(&config::data_dir(), entry)
}

fn is_cached_in(root: &Path, entry: &ModelEntry) -> bool {
    if entry.files.is_empty() {
        return false;
    }
    let dir = model_dir_for_in(root, &entry.id);
    let model_files = entry.files.iter().all(|file| {
        runtime_name(file)
            .map(|name| dir.join(name))
            .is_ok_and(|path| is_nonempty_file(&path))
    });
    model_files && is_nonempty_file(&shared_diarizer_in(root))
}

struct Job {
    url: String,
    expected: String,
    dest: PathBuf,
    part: PathBuf,
    label: String,
    size_hint: u64,
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64 && value.chars().all(|c| c.is_ascii_hexdigit())
}

fn collect_jobs(root: &Path, entry: &ModelEntry) -> Result<Vec<Job>> {
    if entry.repo.trim().is_empty() {
        bail!("Rust model {} has no repository", entry.id);
    }
    if entry.files.is_empty() {
        bail!("Rust model {} has no files", entry.id);
    }
    let repo = entry.repo.trim().trim_matches('/');
    let dir = model_dir_for_in(root, &entry.id);
    std::fs::create_dir_all(&dir)?;
    let mut jobs = Vec::new();

    for file in &entry.files {
        let name = runtime_name(file).map_err(|err| anyhow!(err))?;
        let dest = dir.join(&name);
        if is_nonempty_file(&dest) {
            continue;
        }
        let expected = entry
            .checksums
            .get(file)
            .ok_or_else(|| anyhow!("Rust model {} has no checksum for {file}", entry.id))?;
        if !valid_sha256(expected) {
            bail!("Rust model {} has an invalid checksum for {file}", entry.id);
        }
        jobs.push(Job {
            url: format!(
                "{HF_HOST}/{repo}/resolve/main/{}",
                file.trim_start_matches('/')
            ),
            expected: expected.clone(),
            part: dir.join(format!("{name}.part")),
            dest,
            label: name,
            size_hint: 0,
        });
    }

    let diarizer = shared_diarizer_in(root);
    if !is_nonempty_file(&diarizer) {
        let shared = diarizer.parent().unwrap_or(root);
        std::fs::create_dir_all(shared)?;
        jobs.push(Job {
            url: format!("{HF_HOST}/{DIARIZER_REPO}/resolve/main/{DIARIZER_FILE}"),
            expected: DIARIZER_SHA256.to_string(),
            part: shared.join(format!("{DIARIZER_NAME}.part")),
            dest: diarizer,
            label: DIARIZER_NAME.to_string(),
            size_hint: DIARIZER_SIZE,
        });
    }
    Ok(jobs)
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(None)
        .build()
        .into()
}

fn probe_size(agent: &ureq::Agent, job: &Job) -> u64 {
    let Ok(request) = ureq::http::Request::builder()
        .method(ureq::http::Method::HEAD)
        .uri(job.url.as_str())
        .body(())
    else {
        return job.size_hint;
    };
    let Some(resp) = agent
        .run(request)
        .ok()
        .filter(|resp| resp.status().is_success())
    else {
        return job.size_hint;
    };
    resp.headers()
        .get("content-length")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<u64>().ok())
        .unwrap_or(job.size_hint)
}

fn stream_verified(
    reader: &mut dyn Read,
    job: &Job,
    total: u64,
    done: &mut u64,
    progress: &mut dyn FnMut(u64, u64, Option<&str>),
) -> Result<()> {
    let mut out = File::create(&job.part)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    let mut current = 0u64;
    progress(*done, total, Some(&job.label));
    loop {
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        out.write_all(&buffer[..read])?;
        hasher.update(&buffer[..read]);
        current += read as u64;
        progress(*done + current, total, Some(&job.label));
    }
    out.flush()?;
    drop(out);

    let actual = format!("{:x}", hasher.finalize());
    if !actual.eq_ignore_ascii_case(&job.expected) {
        let _ = std::fs::remove_file(&job.part);
        bail!(
            "checksum mismatch for {}: expected {}, got {actual}",
            job.label,
            job.expected
        );
    }
    if current == 0 {
        let _ = std::fs::remove_file(&job.part);
        bail!("downloaded file {} is empty", job.label);
    }
    std::fs::rename(&job.part, &job.dest)?;
    *done += current;
    progress(*done, total, Some(&job.label));
    Ok(())
}

fn is_qwen(entry: &ModelEntry) -> bool {
    entry.family.eq_ignore_ascii_case("Qwen")
        || entry.id.contains("Qwen3-ASR")
        || entry.repo.contains("Qwen3-ASR")
}

/// Download, verify and cache every missing file for `entry` plus the shared diarizer.
///
/// `progress` receives `(downloaded, total, file)` across all missing files.
pub fn download<F: FnMut(u64, u64, Option<&str>)>(entry: &ModelEntry, progress: F) -> Result<()> {
    download_in(&config::data_dir(), entry, progress)
}

fn download_in<F: FnMut(u64, u64, Option<&str>)>(
    root: &Path,
    entry: &ModelEntry,
    mut progress: F,
) -> Result<()> {
    let mut jobs = collect_jobs(root, entry)?;
    if !jobs.is_empty() {
        let agent = agent();
        for job in &mut jobs {
            job.size_hint = probe_size(&agent, job);
        }
        let total: u64 = jobs.iter().map(|job| job.size_hint).sum();
        let mut done = 0u64;
        for job in &jobs {
            let mut response = agent
                .get(job.url.as_str())
                .call()
                .with_context(|| format!("could not download {} from {}", job.label, job.url))?;
            if !response.status().is_success() {
                bail!("HTTP {} for {}", response.status(), job.url);
            }
            let result = stream_verified(
                &mut response.body_mut().as_reader(),
                job,
                total,
                &mut done,
                &mut progress,
            );
            if let Err(err) = result {
                let _ = std::fs::remove_file(&job.part);
                return Err(err);
            }
        }
    }
    if is_qwen(entry) {
        ensure_qwen_tokenizer(&model_dir_for_in(root, &entry.id))?;
    }
    Ok(())
}

/// Remove the cached files for one Rust model, leaving the shared diarizer intact.
pub fn remove(entry: &ModelEntry) -> Result<u64> {
    remove_in(&config::data_dir(), entry)
}

fn dir_size(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut bytes = 0u64;
    for entry in entries.flatten() {
        if let Ok(meta) = entry.metadata() {
            if meta.is_file() {
                bytes += meta.len();
            } else if meta.is_dir() {
                bytes += dir_size(&entry.path());
            }
        }
    }
    bytes
}

fn remove_in(root: &Path, entry: &ModelEntry) -> Result<u64> {
    let dir = model_dir_for_in(root, &entry.id);
    let freed = dir_size(&dir);
    match std::fs::remove_dir_all(&dir) {
        Ok(()) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(err.into()),
    }
    Ok(freed)
}

/// Generate `tokenizer.json` for Qwen3-ASR from its vocab, merges and tokenizer config.
pub fn ensure_qwen_tokenizer(dir: &Path) -> Result<()> {
    let target = dir.join("tokenizer.json");
    if is_nonempty_file(&target) {
        return Ok(());
    }
    let vocab = std::fs::read_to_string(dir.join("vocab.json"))
        .with_context(|| format!("could not read {}", dir.join("vocab.json").display()))?;
    let merges = std::fs::read_to_string(dir.join("merges.txt"))
        .with_context(|| format!("could not read {}", dir.join("merges.txt").display()))?;
    let tok_config =
        std::fs::read_to_string(dir.join("tokenizer_config.json")).with_context(|| {
            format!(
                "could not read {}",
                dir.join("tokenizer_config.json").display()
            )
        })?;
    let tok_json = build_qwen3_tokenizer_json(&vocab, &merges, &tok_config)?;
    std::fs::write(&target, tok_json)?;
    Ok(())
}

fn build_qwen3_tokenizer_json(vocab: &str, merges: &str, tok_config: &str) -> Result<Vec<u8>> {
    let vocab_val: serde_json::Value = serde_json::from_str(vocab)?;
    let merges_vec: Vec<&str> = merges
        .lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty())
        .collect();
    let tok_cfg: serde_json::Value = serde_json::from_str(tok_config)?;
    let mut added_tokens: Vec<serde_json::Value> = Vec::new();
    if let Some(decoder_map) = tok_cfg["added_tokens_decoder"].as_object() {
        let mut entries: Vec<(u64, &serde_json::Value)> = decoder_map
            .iter()
            .filter_map(|(k, v)| k.parse::<u64>().ok().map(|id| (id, v)))
            .collect();
        entries.sort_by_key(|(id, _)| *id);
        for (id, v) in &entries {
            added_tokens.push(serde_json::json!({
                "id": id,
                "content": v["content"],
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": v["special"]
            }));
        }
    }
    let tokenizer_json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
                    "behavior": "Isolated",
                    "invert": false
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": false,
                    "use_regex": false
                }
            ]
        },
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": false,
            "use_regex": false
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": false,
            "use_regex": false
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab_val,
            "merges": merges_vec
        }
    });
    Ok(serde_json::to_vec(&tokenizer_json)?)
}

#[cfg(test)]
mod tests {
    use super::{
        build_qwen3_tokenizer_json, ensure_qwen_tokenizer, flatten_id, is_cached_in, remove_in,
        runtime_name, stream_verified, Job, DIARIZER_NAME, DIARIZER_SHA256,
    };
    use crate::config::{self, ModelEntry};
    use sha2::{Digest, Sha256};
    use std::collections::HashMap;
    use std::fs;
    use std::io::Cursor;
    use std::path::PathBuf;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "stt-bridge-rust-asr-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn entry(id: &str, files: &[&str]) -> ModelEntry {
        let checksums: HashMap<String, String> = files
            .iter()
            .map(|file| ((*file).to_string(), "0".repeat(64)))
            .collect();
        ModelEntry {
            id: id.to_string(),
            backend: "rust".to_string(),
            repo: "altunenes/parakeet-rs".to_string(),
            files: files.iter().map(|file| (*file).to_string()).collect(),
            checksums,
            ..Default::default()
        }
    }

    #[test]
    fn runtime_names_take_the_basename_and_reject_unsafe_paths() {
        assert_eq!(
            runtime_name("cohere-transcribe-2.0/encoder_model_quantized.onnx").unwrap(),
            "encoder_model_quantized.onnx"
        );
        assert_eq!(
            runtime_name("cohere-transcribe-2.0/alignment_head.onnx_data").unwrap(),
            "alignment_head.onnx_data"
        );
        assert_eq!(
            runtime_name("nemotron-3-diarization/nemotron3_diar_v3.onnx").unwrap(),
            "nemotron3_diar_v3.onnx"
        );
        assert_eq!(runtime_name("ggml-small.bin").unwrap(), "ggml-small.bin");
        for bad in ["", ".", "..", "dir/", "a/../b.bin", "a\\b.bin"] {
            assert!(runtime_name(bad).is_err(), "{bad} should be rejected");
        }
    }

    #[test]
    fn model_ids_flatten_to_safe_directory_names() {
        assert_eq!(
            flatten_id("CohereLabs/cohere-transcribe-2.0"),
            "CohereLabs__cohere-transcribe-2.0"
        );
        assert_eq!(flatten_id("../../escape"), "..__..__escape");
        assert_eq!(flatten_id(""), "invalid-model-id");
        assert!(flatten_id("org/model")
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')));
    }

    #[test]
    fn bundled_rust_entries_have_matching_checksums() {
        let entries = config::registry();
        let rust: Vec<_> = entries
            .iter()
            .filter(|entry| entry.backend == "rust")
            .collect();
        assert_eq!(rust.len(), 10);
        for entry in rust {
            assert!(!entry.repo.is_empty(), "{} has no repo", entry.id);
            assert!(!entry.files.is_empty(), "{} has no files", entry.id);
            assert_eq!(entry.checksums.len(), entry.files.len(), "{}", entry.id);
            for file in &entry.files {
                let checksum = entry
                    .checksums
                    .get(file)
                    .unwrap_or_else(|| panic!("{} has no checksum for {file}", entry.id));
                assert_eq!(checksum.len(), 64, "{} has a short checksum", entry.id);
                assert!(
                    checksum.chars().all(|c| c.is_ascii_hexdigit()),
                    "{} has a non-hex checksum",
                    entry.id
                );
            }
        }
    }

    #[test]
    fn shared_diarizer_sha256_is_valid() {
        assert_eq!(DIARIZER_SHA256.len(), 64);
        assert!(DIARIZER_SHA256.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn cached_requires_all_model_files_and_shared_diarizer() {
        let root = temp_dir("cached");
        let entry = entry("org/model", &["sub/a.onnx", "sub/b.onnx.data"]);
        let dir = root.join("models").join("rust").join("org__model");
        let shared = root.join("models").join("rust").join("shared");
        fs::create_dir_all(&dir).unwrap();
        fs::create_dir_all(&shared).unwrap();
        assert!(!is_cached_in(&root, &entry));

        fs::write(dir.join("a.onnx"), b"a").unwrap();
        fs::write(dir.join("b.onnx.data"), b"b").unwrap();
        assert!(!is_cached_in(&root, &entry));

        fs::write(shared.join(DIARIZER_NAME), b"d").unwrap();
        assert!(is_cached_in(&root, &entry));

        fs::write(dir.join("a.onnx"), b"").unwrap();
        assert!(!is_cached_in(&root, &entry));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn remove_deletes_only_the_model_directory_and_returns_freed_bytes() {
        let root = temp_dir("remove");
        let entry = entry("org/model", &["sub/a.onnx", "sub/b.onnx.data"]);
        let dir = root.join("models").join("rust").join("org__model");
        let shared = root.join("models").join("rust").join("shared");
        fs::create_dir_all(&dir).unwrap();
        fs::create_dir_all(&shared).unwrap();
        fs::write(dir.join("a.onnx"), b"12345").unwrap();
        fs::write(dir.join("b.onnx.data"), b"67").unwrap();
        fs::write(shared.join(DIARIZER_NAME), b"diarizer").unwrap();

        assert_eq!(remove_in(&root, &entry).unwrap(), 7);
        assert!(!dir.exists());
        assert!(shared.join(DIARIZER_NAME).exists());
        assert_eq!(remove_in(&root, &entry).unwrap(), 0);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn stream_verified_checks_sha256_and_publishes_progress() {
        let root = temp_dir("stream");
        let bytes = b"verified payload";
        let expected = format!("{:x}", Sha256::digest(bytes));
        let dest = root.join("model.onnx");
        let job = Job {
            url: String::new(),
            expected,
            part: root.join("model.onnx.part"),
            dest: dest.clone(),
            label: "model.onnx".to_string(),
            size_hint: 0,
        };
        let mut done = 0;
        let mut seen = Vec::new();
        stream_verified(
            &mut Cursor::new(bytes),
            &job,
            bytes.len() as u64,
            &mut done,
            &mut |downloaded, total, file| {
                seen.push((downloaded, total, file.map(str::to_string)));
            },
        )
        .unwrap();
        assert_eq!(fs::read(&dest).unwrap(), bytes);
        assert_eq!(done, bytes.len() as u64);
        assert_eq!(seen.last().unwrap().2.as_deref(), Some("model.onnx"));
        assert_eq!(seen.last().unwrap().0, bytes.len() as u64);

        let mut bad = job;
        bad.expected = "0".repeat(64);
        bad.dest = root.join("bad.onnx");
        bad.part = root.join("bad.onnx.part");
        assert!(stream_verified(
            &mut Cursor::new(bytes),
            &bad,
            bytes.len() as u64,
            &mut done,
            &mut |_, _, _| {}
        )
        .is_err());
        assert!(!bad.part.exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ensure_qwen_tokenizer_generates_valid_tokenizer_json() {
        let root = temp_dir("qwen-tok");
        fs::write(root.join("vocab.json"), r#"{"a": 0, "b": 1}"#).unwrap();
        fs::write(root.join("merges.txt"), "#version: 0.2\na b\n").unwrap();
        fs::write(
            root.join("tokenizer_config.json"),
            r#"{"added_tokens_decoder": {"2": {"content": "<|im_start|>", "special": true}}}"#,
        )
        .unwrap();
        ensure_qwen_tokenizer(&root).unwrap();
        let parsed: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join("tokenizer.json")).unwrap()).unwrap();
        assert_eq!(parsed["model"]["type"], "BPE");
        assert_eq!(parsed["model"]["merges"][0], "a b");
        assert_eq!(parsed["added_tokens"][0]["content"], "<|im_start|>");
        assert!(parsed["added_tokens"][0]["special"].as_bool().unwrap());
        ensure_qwen_tokenizer(&root).unwrap();
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn build_qwen3_tokenizer_json_handles_missing_added_tokens() {
        let json = build_qwen3_tokenizer_json(r#"{"a": 0}"#, "a b", "{}").unwrap();
        let parsed: serde_json::Value = serde_json::from_slice(&json).unwrap();
        assert_eq!(parsed["added_tokens"].as_array().unwrap().len(), 0);
        assert_eq!(parsed["normalizer"]["type"], "NFC");
    }
}
