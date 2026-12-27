#!/bin/sh
# Install STT Bridge from the latest (or a given) GitHub release.
#
#   curl -fsSL https://raw.githubusercontent.com/Marmanvii/stt-bridge/main/install.sh | sh
#   ./install.sh --version v0.1.5 --launch
#
# macOS: installs STT Bridge.app into /Applications.
# Linux: installs the stt-bridge binary into ~/.local/bin.
#
# Downloads go through curl, so nothing carries a quarantine flag and Gatekeeper
# does not block the first launch of the ad-hoc signed bundle.
set -eu

REPO="Marmanvii/stt-bridge"
VERSION=""
LAUNCH=0
DEST=""

die() {
	printf 'install: %s\n' "$*" >&2
	exit 1
}

usage() {
	cat <<'EOF'
Install STT Bridge from a GitHub release.

  --version vX.Y.Z   release to install (default: latest)
  --launch           start the app once installed (macOS)
  --dest DIR         install somewhere other than /Applications (macOS) or
                     ~/.local/bin (Linux)
  -h, --help         this text

Environment: DEST_DIR works like --dest.
EOF
}

while [ $# -gt 0 ]; do
	case "$1" in
	--version)
		[ $# -ge 2 ] || die "--version needs an argument"
		VERSION="$2"
		shift 2
		;;
	--version=*)
		VERSION="${1#--version=}"
		shift
		;;
	--launch)
		LAUNCH=1
		shift
		;;
	--dest)
		[ $# -ge 2 ] || die "--dest needs an argument"
		DEST="$2"
		shift 2
		;;
	--dest=*)
		DEST="${1#--dest=}"
		shift
		;;
	-h | --help)
		usage
		exit 0
		;;
	*) die "unknown argument: $1 (try --help)" ;;
	esac
done

[ -n "$DEST" ] || DEST="${DEST_DIR:-}"

command -v curl >/dev/null 2>&1 || die "curl is required"
command -v shasum >/dev/null 2>&1 || command -v sha256sum >/dev/null 2>&1 ||
	die "shasum or sha256sum is required"

os="$(uname -s)"
arch="$(uname -m)"

if [ -z "$VERSION" ]; then
	VERSION="$(curl -fsSL "https://api.github.com/repos/$REPO/releases/latest" |
		sed -n 's/.*"tag_name" *: *"\([^"]*\)".*/\1/p' | head -n 1)"
	[ -n "$VERSION" ] || die "could not determine the latest release of $REPO"
fi

case "$VERSION" in
v*) ;;
*) VERSION="v$VERSION" ;;
esac

tmp="$(mktemp -d "${TMPDIR:-/tmp}/stt-bridge-install.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT INT TERM

fetch() {
	curl -fsSL -o "$tmp/$1" "https://github.com/$REPO/releases/download/$VERSION/$1" ||
		die "no $1 in release $VERSION"
}

verify() {
	expected="$(sed -n "s/^\([0-9a-f]\{64\}\)  $1\$/\1/p" "$tmp/sha256sums.txt")"
	[ -n "$expected" ] || die "sha256sums.txt has no entry for $1"
	if command -v shasum >/dev/null 2>&1; then
		actual="$(shasum -a 256 "$tmp/$1" | cut -d' ' -f1)"
	else
		actual="$(sha256sum "$tmp/$1" | cut -d' ' -f1)"
	fi
	[ "$actual" = "$expected" ] || die "checksum mismatch for $1"
}

install_macos() {
	[ "$arch" = "arm64" ] || die "the macOS build is arm64 only; $arch is not supported"
	[ -n "$DEST" ] || DEST="/Applications"

	asset="STT-Bridge-macos-arm64.zip"
	echo "Downloading $asset ($VERSION)"
	fetch sha256sums.txt
	fetch "$asset"
	verify "$asset"

	if pgrep -f "$DEST/STT-Bridge.app/Contents/MacOS" >/dev/null 2>&1; then
		echo "Quitting the copy running from $DEST"
		pkill -f "$DEST/STT-Bridge.app/Contents/MacOS" || true
		sleep 1
	fi

	mkdir -p "$DEST" || die "cannot create $DEST"
	rm -rf "$DEST/STT-Bridge.app"
	ditto -x -k "$tmp/$asset" "$DEST" || die "could not unpack the bundle"
	xattr -dr com.apple.quarantine "$DEST/STT-Bridge.app" 2>/dev/null || true

	codesign --verify "$DEST/STT-Bridge.app" 2>/dev/null ||
		die "the installed bundle fails its signature check"

	echo "Installed $VERSION to $DEST/STT-Bridge.app"
	echo "Endpoint http://127.0.0.1:8477/v1 — model weights download on first launch."

	if [ "$LAUNCH" -eq 1 ]; then
		open "$DEST/STT-Bridge.app"
	fi
}

install_linux() {
	[ "$arch" = "x86_64" ] || die "the Linux build is x86_64 only; $arch is not supported"
	[ -n "$DEST" ] || DEST="$HOME/.local/bin"

	asset="stt-bridge-linux-x86_64.tar.gz"
	echo "Downloading $asset ($VERSION)"
	fetch sha256sums.txt
	fetch "$asset"
	verify "$asset"

	mkdir -p "$tmp/unpack" "$DEST" || die "cannot create $DEST"
	tar -xzf "$tmp/$asset" -C "$tmp/unpack" || die "could not unpack the tarball"
	bin="$(find "$tmp/unpack" -type f -name stt-bridge -perm -u+x | head -n 1)"
	[ -n "$bin" ] || die "no stt-bridge binary in $asset"

	install -m 755 "$bin" "$DEST/stt-bridge"
	echo "Installed $VERSION to $DEST/stt-bridge"
	echo "Endpoint http://127.0.0.1:8477/v1 — run stt-bridge, then open settings from the tray."

	case ":$PATH:" in
	*":$DEST:"*) ;;
	*) echo "Add $DEST to PATH to run stt-bridge by name." ;;
	esac

	if [ "$LAUNCH" -eq 1 ]; then
		"$DEST/stt-bridge" >/dev/null 2>&1 &
	fi
}

case "$os" in
Darwin) install_macos ;;
Linux) install_linux ;;
*) die "unsupported platform: $os" ;;
esac
