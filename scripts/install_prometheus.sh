#!/usr/bin/env bash
# Download the pinned Prometheus release into .tools/ and verify its checksum.
set -euo pipefail

VERSION="3.15.1"
DEST="$(cd "$(dirname "$0")/.." && pwd)/.tools"

case "$(uname -s)-$(uname -m)" in
  Darwin-arm64)  PLATFORM="darwin-arm64"; SHA="0d4d3d9837d27e4fcd0bd16d115b1b8d6732a4bf3e69107f1190d9ef653ae471" ;;
  Darwin-x86_64) PLATFORM="darwin-amd64"; SHA="c89fcb30045d8c394c9d93e96cbbee3aaf2448a48326b417e811eb4e528edf88" ;;
  Linux-x86_64)  PLATFORM="linux-amd64";  SHA="6a726885328ad9efebbf36e876ce2fb6225468a71fd1e7ce3ba666d5f4d97a84" ;;
  Linux-aarch64) PLATFORM="linux-arm64";  SHA="ceb6d21493c37ca0b4513b147642797c68cf39a0f50a444d50e1e80c74f21b26" ;;
  *) echo "unsupported platform: $(uname -s)-$(uname -m)" >&2; exit 1 ;;
esac

NAME="prometheus-${VERSION}.${PLATFORM}"
if [[ -x "$DEST/$NAME/prometheus" ]]; then
  echo "already installed: $DEST/$NAME"
  exit 0
fi

mkdir -p "$DEST"
TARBALL="$DEST/$NAME.tar.gz"
curl -fsSL -o "$TARBALL" \
  "https://github.com/prometheus/prometheus/releases/download/v${VERSION}/${NAME}.tar.gz"

ACTUAL="$(shasum -a 256 "$TARBALL" | awk '{print $1}')"
if [[ "$ACTUAL" != "$SHA" ]]; then
  echo "checksum mismatch: expected $SHA, got $ACTUAL" >&2
  rm -f "$TARBALL"
  exit 1
fi

tar -xzf "$TARBALL" -C "$DEST"
rm -f "$TARBALL"
ln -sfn "$NAME" "$DEST/prometheus"
echo "installed: $DEST/$NAME"
