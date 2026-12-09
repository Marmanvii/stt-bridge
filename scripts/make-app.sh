#!/usr/bin/env bash
# Build a release binary and wrap it in a minimal macOS .app bundle
# (LSUIElement keeps it out of the Dock: menu-bar only).
set -euo pipefail
cd "$(dirname "$0")/.."

# rustup installs cargo outside the default PATH for GUI-launched shells
if ! command -v cargo >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  [ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
fi
command -v cargo >/dev/null 2>&1 || { echo "cargo not found — install Rust: https://rustup.rs"; exit 1; }

VERSION="${VERSION:-$(cargo metadata --no-deps --format-version 1 | python3 -c 'import json,sys;print(json.load(sys.stdin)["packages"][0]["version"])')}"
cargo build --release

APP="dist/STT-Bridge.app"
# Old builds under former app names would otherwise stay registered with
# Launch Services and show up as duplicates in launchers.
rm -rf dist
mkdir -p dist
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp target/release/stt-bridge "$APP/Contents/MacOS/stt-bridge"
cp assets/tray.png "$APP/Contents/Resources/tray.png"

cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>STT Bridge</string>
  <key>CFBundleDisplayName</key><string>STT Bridge</string>
  <key>CFBundleIdentifier</key><string>dev.marmanvii.stt-bridge</string>
  <key>CFBundleExecutable</key><string>stt-bridge</string>
  <key>CFBundleIconFile</key><string>tray.png</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>__VERSION__</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>12.0</string>
  <key>LSUIElement</key><true/>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSLocalNetworkUsageDescription</key>
  <string>STT Bridge listens on 127.0.0.1 for transcription requests from local apps.</string>
</dict>
</plist>
PLIST

/usr/bin/sed -i '' "s/__VERSION__/$VERSION/" "$APP/Contents/Info.plist" 2>/dev/null || \
  sed -i "s/__VERSION__/$VERSION/" "$APP/Contents/Info.plist"

# Ad-hoc signing gives the bundle a stable identity, so macOS remembers
# permission decisions instead of asking again after every rebuild.
codesign --force --sign - --timestamp=none "$APP" 2>/dev/null || \
  echo "warning: ad-hoc signing failed; permission prompts may repeat"

echo "built $APP"
echo "run with: open '$APP'   (or drag it to /Applications)"
echo "binary size: $(du -h target/release/stt-bridge | cut -f1)"
