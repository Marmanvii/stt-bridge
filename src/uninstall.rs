//! Removing the app and what it left on disk. The UI collects a plan here and a
//! detached shell does the deleting after the process is gone, since the bundle and
//! the venv are both in use while the app runs.

use std::path::{Path, PathBuf};

/// Where `huggingface_hub` caches checkpoints, honouring the same variables.
pub fn hub_cache() -> PathBuf {
    if let Some(dir) = std::env::var_os("HF_HUB_CACHE") {
        return PathBuf::from(dir);
    }
    if let Some(home) = std::env::var_os("HF_HOME") {
        return PathBuf::from(home).join("hub");
    }
    user_home().join(".cache/huggingface/hub")
}

fn user_home() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Some(dir) = std::env::var_os("USERPROFILE").filter(|dir| !dir.is_empty()) {
            return PathBuf::from(dir);
        }
        if let (Some(drive), Some(path)) = (
            std::env::var_os("HOMEDRIVE").filter(|dir| !dir.is_empty()),
            std::env::var_os("HOMEPATH").filter(|dir| !dir.is_empty()),
        ) {
            let mut home = PathBuf::from(drive);
            home.push(path);
            return home;
        }
        PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
    }
    #[cfg(not(target_os = "windows"))]
    {
        PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
    }
}

/// Homebrew keeps receipts for what it installed; deleting the bundle behind its
/// back leaves `brew list` pointing at something that no longer exists.
pub fn installed_by_brew() -> bool {
    [
        "/opt/homebrew/Caskroom/stt-bridge",
        "/usr/local/Caskroom/stt-bridge",
    ]
    .iter()
    .any(|dir| Path::new(dir).is_dir())
}

/// `/Applications/STT-Bridge.app` when running from a bundle, `None` for a dev build.
pub fn bundle_path() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let bundle = exe.ancestors().nth(3)?;
    if bundle.extension().is_some_and(|ext| ext == "app") {
        Some(bundle.to_path_buf())
    } else {
        None
    }
}

/// Registry ids are `org/name`; the cache spells that `models--org--name`.
pub fn model_dir(id: &str) -> Option<PathBuf> {
    model_dir_in(&hub_cache(), id)
}

fn model_dir_in(hub: &Path, id: &str) -> Option<PathBuf> {
    let (org, name) = id.split_once('/')?;
    let safe = |s: &str| {
        !s.is_empty()
            && s.len() < 96
            && s.chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
    };
    if !safe(org) || !safe(name) {
        return None;
    }
    Some(hub.join(format!("models--{org}--{name}")))
}

/// Checkpoints this app downloaded, deduplicated and validated against `model_dir`.
pub fn recorded_models(support: &Path) -> Vec<String> {
    let Ok(text) = std::fs::read_to_string(support.join("models-used.txt")) else {
        return Vec::new();
    };
    let mut models: Vec<String> = Vec::new();
    for line in text.lines().map(str::trim) {
        if line.is_empty() || models.iter().any(|seen| seen == line) {
            continue;
        }
        if model_dir(line).is_some() {
            models.push(line.to_string());
        }
    }
    models
}

/// One recorded checkpoint, with the blobs it owns in the shared cache.
pub struct CachedModel {
    pub id: String,
    pub dir: PathBuf,
    /// Blob files this checkpoint references that no other cached repo does.
    pub exclusive_blobs: Vec<PathBuf>,
    pub size: u64,
}

pub fn cached_models(ids: &[String]) -> Vec<CachedModel> {
    cached_models_in(&hub_cache(), ids)
}

fn cached_models_in(hub: &Path, ids: &[String]) -> Vec<CachedModel> {
    let shared = shared_blobs(hub);
    ids.iter()
        .filter_map(|id| {
            let dir = model_dir_in(hub, id)?;
            if !dir.is_dir() {
                return None;
            }
            let mut size = own_size(&dir);
            let mut exclusive_blobs: Vec<PathBuf> = Vec::new();
            for target in repo_blobs(&dir) {
                if shared.get(&target).copied().unwrap_or(0) > 1
                    || exclusive_blobs.iter().any(|seen| seen == &target)
                {
                    continue;
                }
                size += std::fs::metadata(&target)
                    .map(|meta| meta.len())
                    .unwrap_or(0);
                exclusive_blobs.push(target);
            }
            Some(CachedModel {
                id: id.clone(),
                dir,
                exclusive_blobs,
                size,
            })
        })
        .collect()
}

/// How many cached checkpoints reference each blob target in the shared store.
fn shared_blobs(hub: &Path) -> std::collections::HashMap<PathBuf, usize> {
    let mut counts = std::collections::HashMap::new();
    let Ok(entries) = std::fs::read_dir(hub) else {
        return counts;
    };
    for entry in entries.flatten() {
        if !entry.file_name().to_string_lossy().starts_with("models--") {
            continue;
        }
        for target in repo_blobs(&entry.path()) {
            *counts.entry(target).or_insert(0) += 1;
        }
    }
    counts
}

/// Symlink targets below a repo's `blobs/` and `snapshots/` folders.
fn repo_blobs(dir: &Path) -> Vec<PathBuf> {
    fn walk(path: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(path) else {
            return;
        };
        for entry in entries.flatten() {
            let child = entry.path();
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            if kind.is_symlink() {
                if let Ok(target) = std::fs::canonicalize(&child) {
                    out.push(target);
                }
            } else if kind.is_dir() {
                walk(&child, out);
            }
        }
    }
    let mut out = Vec::new();
    walk(&dir.join("blobs"), &mut out);
    walk(&dir.join("snapshots"), &mut out);
    out.sort();
    out.dedup();
    out
}

/// Files that live inside `path` itself; linked blobs are counted separately.
fn own_size(path: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(path) else {
        return 0;
    };
    let mut total = 0;
    for entry in entries.flatten() {
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if kind.is_symlink() {
            continue;
        }
        total += if kind.is_dir() {
            own_size(&entry.path())
        } else {
            entry.metadata().map(|meta| meta.len()).unwrap_or(0)
        };
    }
    total
}

/// Size of the files below `path`. Links are followed but each inode is counted
/// once, because the cache keeps weights in a store that repos link into.
pub fn dir_size(path: &Path) -> u64 {
    size_of(path, &mut std::collections::HashSet::new())
}

fn size_of(path: &Path, seen: &mut std::collections::HashSet<PathBuf>) -> u64 {
    let Ok(entries) = std::fs::read_dir(path) else {
        return 0;
    };
    let mut total = 0;
    for entry in entries.flatten() {
        let child = entry.path();
        let Ok(meta) = std::fs::metadata(&child) else {
            continue;
        };
        let key = std::fs::canonicalize(&child).unwrap_or_else(|_| child.clone());
        if !seen.insert(key) {
            continue;
        }
        if meta.is_dir() {
            total += size_of(&child, seen);
        } else {
            total += meta.len();
        }
    }
    total
}

pub fn human_size(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["KB", "MB", "GB", "TB"];
    if bytes < 1024 {
        return format!("{bytes} B");
    }
    let mut size = bytes as f64 / 1024.0;
    let mut unit = 0;
    while size >= 1024.0 && unit + 1 < UNITS.len() {
        size /= 1024.0;
        unit += 1;
    }
    if size >= 10.0 {
        format!("{size:.0} {}", UNITS[unit])
    } else {
        format!("{size:.1} {}", UNITS[unit])
    }
}

fn quote(path: &Path) -> String {
    format!("'{}'", path.to_string_lossy().replace('\'', r"'\''"))
}

/// Run the deletions from a shell that outlives this process. The sidecar and the
/// bundle are removed first, and the sleep gives the app time to exit cleanly.
pub fn spawn_removal(paths: &[PathBuf]) -> std::io::Result<()> {
    let mut script = String::from("sleep 1; rm -rf --");
    for path in paths {
        script.push(' ');
        script.push_str(&quote(path));
    }
    std::process::Command::new("/bin/sh")
        .arg("-c")
        .arg(script)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_paths_follow_the_model_id() {
        let dir = model_dir("CohereLabs/cohere-transcribe-2.0").expect("valid id");
        assert!(dir.ends_with("models--CohereLabs--cohere-transcribe-2.0"));
    }

    #[test]
    fn rejects_ids_that_could_escape_the_cache() {
        assert!(model_dir("../../../etc/passwd").is_none());
        assert!(model_dir("org").is_none());
        assert!(model_dir("org/name; rm -rf /").is_none());
        assert!(model_dir("/abs/path").is_none());
    }

    #[test]
    fn symlinked_files_are_counted_once() {
        let dir = std::env::temp_dir().join(format!("sttb-size-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("blobs")).unwrap();
        std::fs::write(dir.join("blobs/a"), vec![0u8; 1000]).unwrap();
        std::fs::create_dir_all(dir.join("snapshots")).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(dir.join("blobs/a"), dir.join("snapshots/a")).unwrap();
        assert_eq!(dir_size(&dir), 1000);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_blob_shared_by_two_checkpoints_is_not_counted_as_reclaimable() {
        let hub = std::env::temp_dir().join(format!("sttb-hub-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&hub);
        let store = hub.join("blobs/aa");
        std::fs::create_dir_all(&store).unwrap();
        std::fs::write(store.join("shared"), vec![0u8; 500]).unwrap();

        for repo in ["models--org--one", "models--org--two"] {
            std::fs::create_dir_all(hub.join(repo).join("blobs")).unwrap();
            std::os::unix::fs::symlink(store.join("shared"), hub.join(repo).join("blobs/shared"))
                .unwrap();
        }

        let one = cached_models_in(&hub, &["org/one".to_string()]);
        assert_eq!(one.len(), 1);
        assert!(
            one[0].exclusive_blobs.is_empty(),
            "shared blob is not exclusive"
        );
        assert_eq!(one[0].size, 0);

        std::fs::remove_dir_all(hub.join("models--org--two")).unwrap();
        let one = cached_models_in(&hub, &["org/one".to_string()]);
        assert_eq!(one[0].exclusive_blobs.len(), 1);
        assert_eq!(one[0].size, 500);
        let _ = std::fs::remove_dir_all(&hub);
    }

    #[test]
    fn removal_happens_after_this_process_returns() {
        let dir = std::env::temp_dir().join(format!("sttb-rm-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("file"), b"x").unwrap();

        spawn_removal(std::slice::from_ref(&dir)).unwrap();
        std::thread::sleep(std::time::Duration::from_secs(2));
        assert!(!dir.exists(), "the detached shell should have removed it");
    }

    #[test]
    fn sizes_read_sensibly() {
        assert_eq!(human_size(999), "999 B");
        assert_eq!(human_size(1024), "1.0 KB");
        assert_eq!(human_size(4 * 1024 * 1024 * 1024), "4.0 GB");
    }

    #[test]
    fn single_quotes_in_paths_cannot_break_the_script() {
        assert_eq!(quote(Path::new("/tmp/it's")), r"'/tmp/it'\''s'");
    }
}
