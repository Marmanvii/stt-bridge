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

cargo build --release

APP="dist/Cohere STT.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp target/release/cohere-stt-tray "$APP/Contents/MacOS/cohere-stt-tray"
cp assets/tray.png "$APP/Contents/Resources/tray.png"

cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Cohere STT</string>
  <key>CFBundleDisplayName</key><string>Cohere STT</string>
  <key>CFBundleIdentifier</key><string>dev.marmanvii.cohere-stt</string>
  <key>CFBundleExecutable</key><string>cohere-stt-tray</string>
  <key>CFBundleIconFile</key><string>tray.png</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.1.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>12.0</string>
  <key>LSUIElement</key><true/>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST

echo "built $APP"
echo "run with: open '$APP'   (or drag it to /Applications)"
echo "binary size: $(du -h target/release/cohere-stt-tray | cut -f1)"
