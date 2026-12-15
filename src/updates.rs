//! Version check and self-update against GitHub releases. No HTTP client in the
//! dependency tree, so requests go through `curl`, which ships with macOS and is
//! present wherever `install.sh` ran.

use anyhow::{anyhow, Context, Result};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const REPO: &str = "Marmanvii/stt-bridge";

#[cfg(target_os = "macos")]
const ASSET: &str = "STT-Bridge-macos-arm64.zip";
#[cfg(not(target_os = "macos"))]
const ASSET: &str = "stt-bridge-linux-x86_64.tar.gz";

#[derive(Clone, Debug)]
pub struct Release {
    pub version: String,
    pub asset: String,
    pub sums: String,
    pub page: String,
}

pub fn current() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// `Some` only when the published tag is newer than the running build.
pub fn check() -> Result<Option<Release>> {
    let json = latest_json()?;
    let Some(release) = release_from(&json)? else {
        return Ok(None);
    };
    if !is_newer(current(), &release.version) {
        return Ok(None);
    }
    Ok(Some(release))
}

fn latest_json() -> Result<serde_json::Value> {
    let body = curl(&format!(
        "https://api.github.com/repos/{REPO}/releases/latest"
    ))?;
    serde_json::from_slice(&body).context("release json")
}

fn release_from(json: &serde_json::Value) -> Result<Option<Release>> {
    let Some(tag) = json["tag_name"].as_str() else {
        return Ok(None);
    };
    let version = tag.trim_start_matches('v').to_string();
    let asset_url = |name: &str| {
        json["assets"]
            .as_array()
            .and_then(|assets| {
                assets
                    .iter()
                    .find(|asset| asset["name"].as_str() == Some(name))
            })
            .and_then(|asset| asset["browser_download_url"].as_str())
            .map(str::to_string)
    };
    Ok(Some(Release {
        asset: asset_url(ASSET).ok_or_else(|| anyhow!("{ASSET} missing from the release"))?,
        sums: asset_url("sha256sums.txt").ok_or_else(|| anyhow!("sha256sums.txt missing"))?,
        page: json["html_url"].as_str().unwrap_or_default().to_string(),
        version,
    }))
}

/// Download the archive and check it against the release's checksum list.
pub fn download(release: &Release) -> Result<PathBuf> {
    let dir = std::env::temp_dir().join(format!("stt-bridge-update-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let archive = dir.join(ASSET);

    std::fs::write(&archive, curl(&release.asset)?).context("download failed")?;
    let sums = String::from_utf8(curl(&release.sums)?).context("checksum list")?;
    let expected = sums
        .lines()
        .find_map(|line| {
            let (hash, name) = line.split_once("  ")?;
            (name.trim() == ASSET).then(|| hash.trim().to_string())
        })
        .ok_or_else(|| anyhow!("no checksum for {ASSET}"))?;

    let actual = Command::new("shasum")
        .args(["-a", "256"])
        .arg(&archive)
        .output()?;
    let actual = String::from_utf8_lossy(&actual.stdout)
        .split_whitespace()
        .next()
        .unwrap_or_default()
        .to_string();
    anyhow::ensure!(actual == expected, "checksum mismatch, not installing");
    Ok(archive)
}

/// Replace the installed copy and reopen it once this process is gone.
pub fn apply(archive: &Path) -> Result<()> {
    let bundle =
        crate::uninstall::bundle_path().ok_or_else(|| anyhow!("not running from a bundle"))?;
    apply_to(archive, &bundle, true)
}

/// Swap `bundle` for the copy inside `archive`, once this process has exited.
fn apply_to(archive: &Path, bundle: &Path, relaunch: bool) -> Result<()> {
    anyhow::ensure!(
        cfg!(target_os = "macos"),
        "self-update is macOS only; run install.sh on this platform"
    );
    let parent = bundle
        .parent()
        .ok_or_else(|| anyhow!("bundle has no parent"))?;
    let mut script = format!(
        "sleep 1; rm -rf {bundle}; ditto -x -k {archive} {parent}; \
         xattr -dr com.apple.quarantine {bundle}",
        bundle = quote(bundle),
        archive = quote(archive),
        parent = quote(parent),
    );
    if relaunch {
        script.push_str(&format!("; open {}", quote(bundle)));
    }
    spawn(&script)
}

/// Opens the release page, for platforms that cannot swap themselves.
pub fn open_page(url: &str) {
    if url.is_empty() {
        return;
    }
    let _ = Command::new("open").arg(url).spawn();
}

fn curl(url: &str) -> Result<Vec<u8>> {
    let out = Command::new("curl")
        .args([
            "-fsSL",
            "--max-time",
            "120",
            "-H",
            "Accept: application/vnd.github+json",
        ])
        .arg(url)
        .stderr(Stdio::null())
        .output()
        .context("curl is required to check for updates")?;
    anyhow::ensure!(out.status.success(), "request failed: {url}");
    Ok(out.stdout)
}

fn quote(path: &Path) -> String {
    format!("'{}'", path.to_string_lossy().replace('\'', r"'\''"))
}

fn spawn(script: &str) -> Result<()> {
    Command::new("/bin/sh")
        .arg("-c")
        .arg(script)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    Ok(())
}

/// Compare `major.minor.patch`, ignoring any pre-release suffix.
pub fn is_newer(current: &str, remote: &str) -> bool {
    match (parse(current), parse(remote)) {
        (Some(current), Some(remote)) => remote > current,
        _ => false,
    }
}

fn parse(version: &str) -> Option<(u32, u32, u32)> {
    let core = version
        .trim()
        .trim_start_matches('v')
        .split(['-', '+'])
        .next()?;
    let mut parts = core.split('.').map(|part| part.parse::<u32>().ok());
    Some((
        parts.next()??,
        parts.next().unwrap_or(Some(0))?,
        parts.next().unwrap_or(Some(0))?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn newer_versions_win() {
        assert!(is_newer("0.1.8", "0.1.9"));
        assert!(is_newer("0.1.9", "0.2.0"));
        assert!(is_newer("0.9.9", "1.0.0"));
        assert!(is_newer("1.0.0", "1.0.1-beta.1"));
        assert!(is_newer("1.2", "1.2.1"));
    }

    #[test]
    fn nothing_to_do_when_equal_or_older() {
        assert!(!is_newer("0.1.9", "0.1.9"));
        assert!(!is_newer("0.2.0", "0.1.9"));
        assert!(!is_newer("1.0.0", "1.0.0-rc1"));
        assert!(!is_newer("0.1.8", "not-a-version"));
    }

    #[test]
    #[ignore = "talks to GitHub"]
    fn the_published_archive_downloads_and_matches_its_checksum() {
        let json = latest_json().expect("release json");
        let release = release_from(&json).expect("parse").expect("a release");
        let archive = download(&release).expect("download");
        let head = std::fs::read(&archive).expect("read");
        assert!(head.starts_with(b"PK") || head.starts_with(&[0x1f, 0x8b]));
        let _ = std::fs::remove_dir_all(archive.parent().unwrap());
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn the_swap_replaces_the_bundle_in_place() {
        let root = std::env::temp_dir().join(format!("sttb-swap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let staged = root.join("new/STT-Bridge.app");
        std::fs::create_dir_all(&staged).unwrap();
        std::fs::write(staged.join("marker"), b"new").unwrap();
        let archive = root.join("update.zip");
        assert!(
            Command::new("ditto")
                .args(["-c", "-k", "--keepParent"])
                .arg(&staged)
                .arg(&archive)
                .status()
                .map(|status| status.success())
                .unwrap_or(false),
            "ditto should build the test archive"
        );

        let target = root.join("target/STT-Bridge.app");
        std::fs::create_dir_all(&target).unwrap();
        std::fs::write(target.join("marker"), b"old").unwrap();

        apply_to(&archive, &target, false).unwrap();
        std::thread::sleep(std::time::Duration::from_secs(2));

        let marker = std::fs::read(target.join("marker")).expect("bundle was replaced");
        assert_eq!(marker, b"new");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_tag_prefix_is_ignored() {
        assert_eq!(parse("v0.1.9"), Some((0, 1, 9)));
        assert_eq!(parse("1.2"), Some((1, 2, 0)));
        assert_eq!(parse("junk"), None);
    }
}
