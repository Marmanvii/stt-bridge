//! Model files and the local cache for the native TinyASR backend.

use crate::config::{self, ModelEntry};
use anyhow::{anyhow, bail, Context, Result};
use flate2::read::GzDecoder;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};

/// Registry entry for a TinyASR model id.
pub fn entry(model: &str) -> Option<ModelEntry> {
    config::registry()
        .into_iter()
        .find(|entry| entry.id == model && entry.backend == "tinyasr")
}

/// Directory holding decompressed TinyASR files.
pub fn model_dir() -> PathBuf {
    config::data_dir().join("models").join("tinyasr")
}

/// Runtime file name for a repository path such as `models/en.tzf.gz`.
pub fn runtime_name(repo_path: &str) -> Result<String> {
    let relative = repo_path.strip_prefix("models/").unwrap_or(repo_path);
    if relative.is_empty()
        || relative.contains('/')
        || relative.contains('\\')
        || relative.contains("..")
    {
        bail!("unsafe TinyASR model path: {repo_path}");
    }
    Ok(relative.strip_suffix(".gz").unwrap_or(relative).to_string())
}

/// Local path of a decompressed runtime file.
pub fn runtime_path(repo_path: &str) -> PathBuf {
    match runtime_name(repo_path) {
        Ok(name) => model_dir().join(name),
        Err(_) => model_dir().join("invalid-model-path"),
    }
}

/// Whether every runtime file for a TinyASR entry is already present.
pub fn is_cached(entry: &ModelEntry) -> bool {
    is_cached_in(&model_dir(), entry)
}

fn is_cached_in(dir: &Path, entry: &ModelEntry) -> bool {
    if entry.files.is_empty() {
        return false;
    }
    entry.files.iter().all(|file| {
        runtime_name(file)
            .map(|name| dir.join(name))
            .is_ok_and(|path| {
                std::fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.len() > 0)
            })
    })
}

/// Download, verify and decompress the files for a TinyASR entry.
///
/// Progress is reported per file as `(downloaded, total, file)`. A total of 0
/// means the server did not send a Content-Length for that file.
pub fn download(
    entry: &ModelEntry,
    mut progress: impl FnMut(u64, u64, Option<&str>),
) -> Result<()> {
    if entry.repo.trim().is_empty() {
        bail!("TinyASR model {} has no repository", entry.id);
    }
    if entry.files.is_empty() {
        bail!("TinyASR model {} has no files", entry.id);
    }
    let dir = model_dir();
    std::fs::create_dir_all(&dir)?;
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(None)
        .build()
        .into();

    for file in &entry.files {
        let name = runtime_name(file)?;
        let target = dir.join(&name);
        if std::fs::metadata(&target).is_ok_and(|meta| meta.len() > 0) {
            continue;
        }
        let expected = entry
            .checksums
            .get(file)
            .ok_or_else(|| anyhow!("TinyASR model {} has no checksum for {file}", entry.id))?;
        if expected.len() != 64 || !expected.chars().all(|c| c.is_ascii_hexdigit()) {
            bail!(
                "TinyASR model {} has an invalid checksum for {file}",
                entry.id
            );
        }

        let url = format!(
            "https://huggingface.co/{}/resolve/main/{}",
            entry.repo.trim_matches('/'),
            file
        );
        let mut response = agent
            .get(url.as_str())
            .call()
            .with_context(|| format!("could not download {file} from {url}"))?;
        let total = response
            .headers()
            .get("content-length")
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(0);

        let gz_path = dir.join(format!("{name}.gz.part"));
        let out_path = dir.join(format!("{name}.part"));
        let _ = std::fs::remove_file(&gz_path);
        let _ = std::fs::remove_file(&out_path);

        let result = {
            let mut reader = response.body_mut().as_reader();
            save_file(
                &mut reader,
                &mut progress,
                file,
                expected,
                &name,
                total,
                &gz_path,
                &out_path,
                &target,
            )
        };
        let _ = std::fs::remove_file(&gz_path);
        if let Err(err) = result {
            let _ = std::fs::remove_file(&out_path);
            let _ = std::fs::remove_file(&target);
            return Err(err);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn save_file(
    reader: &mut dyn Read,
    progress: &mut dyn FnMut(u64, u64, Option<&str>),
    file: &str,
    expected: &str,
    name: &str,
    total: u64,
    gz_path: &Path,
    out_path: &Path,
    target: &Path,
) -> Result<()> {
    let mut gz = File::create(gz_path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    let mut downloaded = 0u64;
    progress(0, total, Some(name));
    loop {
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        gz.write_all(&buffer[..read])?;
        hasher.update(&buffer[..read]);
        downloaded += read as u64;
        progress(downloaded, total, Some(name));
    }
    gz.flush()?;
    drop(gz);

    let actual = format!("{:x}", hasher.finalize());
    if !actual.eq_ignore_ascii_case(expected) {
        bail!("checksum mismatch for {file}: expected {expected}, got {actual}");
    }

    let gz = File::open(gz_path)?;
    let mut decoder = GzDecoder::new(BufReader::new(gz));
    let mut out = File::create(out_path)?;
    std::io::copy(&mut decoder, &mut out)?;
    out.flush()?;
    drop(out);
    std::fs::rename(out_path, target)?;
    Ok(())
}

/// Remove the runtime files for a TinyASR entry and return freed bytes.
pub fn remove(entry: &ModelEntry) -> Result<u64> {
    remove_in(&model_dir(), entry)
}

fn remove_in(dir: &Path, entry: &ModelEntry) -> Result<u64> {
    let mut freed = 0u64;
    for file in &entry.files {
        let name = runtime_name(file)?;
        let target = dir.join(&name);
        if let Ok(meta) = std::fs::metadata(&target) {
            freed += meta.len();
        }
        match std::fs::remove_file(&target) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.into()),
        }
        let _ = std::fs::remove_file(dir.join(format!("{name}.gz.part")));
        let _ = std::fs::remove_file(dir.join(format!("{name}.part")));
    }
    Ok(freed)
}

#[cfg(test)]
mod tests {
    use super::{is_cached_in, remove_in, runtime_name};
    use crate::config::ModelEntry;
    use std::collections::HashMap;
    use std::fs;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "stt-bridge-tinyasr-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn entry(files: &[&str]) -> ModelEntry {
        ModelEntry {
            id: "tinyasr/test".to_string(),
            backend: "tinyasr".to_string(),
            files: files.iter().map(|file| file.to_string()).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn runtime_names_strip_the_models_prefix_and_gz_suffix() {
        assert_eq!(
            runtime_name("models/en-es-it-pt.tzf.gz").unwrap(),
            "en-es-it-pt.tzf"
        );
        assert_eq!(
            runtime_name("models/tinylid.bin.gz").unwrap(),
            "tinylid.bin"
        );
        assert!(runtime_name("models/../secret.tzf.gz").is_err());
        assert!(runtime_name("models/sub/file.tzf.gz").is_err());
        assert!(runtime_name("").is_err());
    }

    #[test]
    fn cached_requires_every_runtime_file() {
        let dir = temp_dir("cached");
        let entry = entry(&["models/a.tzf.gz", "models/vad.onnx.gz"]);
        fs::write(dir.join("a.tzf"), b"x").unwrap();
        assert!(!is_cached_in(&dir, &entry));
        fs::write(dir.join("vad.onnx"), b"y").unwrap();
        assert!(is_cached_in(&dir, &entry));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn remove_deletes_runtime_files_and_reports_bytes() {
        let dir = temp_dir("remove");
        let entry = entry(&["models/a.tzf.gz", "models/vad.onnx.gz"]);
        fs::write(dir.join("a.tzf"), b"12345").unwrap();
        fs::write(dir.join("vad.onnx"), b"67").unwrap();
        assert_eq!(remove_in(&dir, &entry).unwrap(), 7);
        assert!(!dir.join("a.tzf").exists());
        assert!(!dir.join("vad.onnx").exists());
        assert_eq!(remove_in(&dir, &entry).unwrap(), 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn checksum_map_is_optional_for_deserializing_old_entries() {
        let parsed: ModelEntry =
            serde_json::from_str(r#"{"id":"org/model","backend":"","files":["a.bin"]}"#).unwrap();
        assert!(parsed.checksums.is_empty());
        let mut checksums = HashMap::new();
        checksums.insert("a.bin".to_string(), "0".repeat(64));
        assert_eq!(checksums.len(), 1);
    }
}
