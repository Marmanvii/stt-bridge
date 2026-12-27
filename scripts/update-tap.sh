#!/usr/bin/env bash
# Refresh the cask in Marmanvii/homebrew-tap from a published release.
#
#   ./scripts/update-tap.sh            # latest release
#   ./scripts/update-tap.sh 0.1.4      # specific version
#
# Requires gh and a working git identity. Set TAP_REPO to point elsewhere.
set -euo pipefail
cd "$(dirname "$0")/.."

TAP_REPO="${TAP_REPO:-Marmanvii/homebrew-tap}"
APP_REPO="${APP_REPO:-Marmanvii/stt-bridge}"
VERSION="${1:-}"

if [ -z "$VERSION" ]; then
  VERSION="$(gh release view --repo "$APP_REPO" --json tagName -q '.tagName' | sed 's/^v//')"
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

echo "release $VERSION from $APP_REPO"
gh release download "v$VERSION" --repo "$APP_REPO" \
  --pattern "STT-Bridge-macos-arm64.zip" --dir "$work"
sha="$(shasum -a 256 "$work/STT-Bridge-macos-arm64.zip" | cut -d' ' -f1)"
echo "sha256 $sha"

git clone --quiet "https://github.com/$TAP_REPO" "$work/tap"
cask="$work/tap/Casks/stt-bridge.rb"

sed -E "s/version \"[^\"]+\"/version \"$VERSION\"/; s/sha256 \"[^\"]+\"/sha256 \"$sha\"/" \
  "$cask" > "$cask.tmp" && mv "$cask.tmp" "$cask"

if git -C "$work/tap" diff --quiet; then
  echo "cask already at $VERSION"
  exit 0
fi

git -C "$work/tap" -c user.name="Marmanvii" \
  -c user.email="$(gh api user --jq '.email // empty')" \
  commit -qam "stt-bridge $VERSION"
git -C "$work/tap" push -q origin HEAD
echo "tap updated to $VERSION"
