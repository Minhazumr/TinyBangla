#!/usr/bin/env bash
# Fetch TinyBangla v0.1.0 binary weights (release assets, not git-tree files)
# and verify them against CHECKSUMS.sha256 before installing anything.
#
# Assets (basenames on the release; destinations from CHECKSUMS.sha256):
#   personal_v5.bin            -> kotlin/assets/model/personal_v5.bin
#   store_v3.bin               -> kotlin/assets/model/store_v3.bin
#   personal_model_v5_int8.npz -> personal_model_v5_int8.npz
#   store_model_v3_int8.npz    -> store_model_v3_int8.npz
#
# The v0.1.0 release is published on GitHub. If a download fails, this
# script exits non-zero with the URL it tried; nothing is installed.
#
# Override the download base (mirror / local testing):
#   TINYBANGLA_RELEASE_BASE=https://example.com/tinybangla/v0.1.0 ./fetch_weights.sh
#   TINYBANGLA_RELEASE_BASE=file:///path/to/release-assets  ./fetch_weights.sh
#   TINYBANGLA_RELEASE_BASE=/path/to/release-assets         ./fetch_weights.sh
# Usage: ./fetch_weights.sh [--force]   (--force: re-download even if
#                                        present files already verify)
set -eu
cd "$(dirname "$0")"
ROOT="$(pwd)"
BASE="${TINYBANGLA_RELEASE_BASE:-https://github.com/Minhazumr/TinyBangla/releases/download/v0.1.0}"
BASE="${BASE%/}"
FORCE=0
for arg in "$@"; do
  case "$arg" in
    --force) FORCE=1 ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) echo "ERROR: unknown argument: $arg (try --help)" >&2; exit 2 ;;
  esac
done

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    echo "ERROR: need sha256sum or shasum to verify downloads." >&2
    exit 1
  fi
}

download() {  # $1 = asset basename, $2 = destination file
  case "$BASE" in
    /*)  # plain local directory (offline mirror / tests)
      if [ ! -f "$BASE/$1" ]; then
        echo "ERROR: asset not found: $BASE/$1" >&2; return 1
      fi
      cp "$BASE/$1" "$2" ;;
    *)
      url="$BASE/$1"
      if command -v curl >/dev/null 2>&1; then
        curl -fsSL --retry 2 -o "$2" "$url" || return 1
      elif command -v wget >/dev/null 2>&1; then
        wget -O "$2" "$url" || return 1
      else
        echo "ERROR: need curl or wget to download $url" >&2; return 1
      fi ;;
  esac
}

if [ ! -f CHECKSUMS.sha256 ]; then
  echo "ERROR: CHECKSUMS.sha256 not found in $ROOT; cannot verify weights." >&2
  echo "Run this from a TinyBangla checkout that contains CHECKSUMS.sha256." >&2
  exit 1
fi

# Parse "<sha256>  <relative destination>" lines.
ENTRIES="$(awk 'NF >= 2 {print $1, $2}' CHECKSUMS.sha256)"
if [ -z "$ENTRIES" ]; then
  echo "ERROR: CHECKSUMS.sha256 is empty or unparseable." >&2; exit 1
fi

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
# shellcheck disable=SC2086
echo "$ENTRIES" | while read -r want rel; do
  dest="$ROOT/$rel"
  if [ "$FORCE" -eq 0 ] && [ -f "$dest" ] && [ "$(sha256_of "$dest")" = "$want" ]; then
    echo "OK (already present, checksum verified): $rel"
    continue
  fi
  asset="$(basename "$rel")"
  mkdir -p "$STAGE/$(dirname "$rel")"
  echo "Downloading $asset -> $rel"
  echo "  from: $BASE/$asset"
  if ! download "$asset" "$STAGE/$rel"; then
    echo "ERROR: download failed for $asset from $BASE/$asset" >&2
    echo "Download failed; check network/release availability, or the" >&2
    echo "base URL is wrong. Set TINYBANGLA_RELEASE_BASE to a mirror that" >&2
    echo "hosts the assets listed in CHECKSUMS.sha256 and retry." >&2
    echo "Nothing was installed." >&2
    exit 1
  fi
  got="$(sha256_of "$STAGE/$rel")"
  if [ "$got" != "$want" ]; then
    echo "ERROR: checksum mismatch for $rel" >&2
    echo "  expected: $want" >&2
    echo "  got:      $got" >&2
    echo "Refusing to install unverified weights. Nothing was installed." >&2
    exit 1
  fi
  echo "  checksum OK: $rel"
  echo "$rel" >> "$STAGE/.install-list"
done
# Note: the loop above is the last stage of a pipeline, so a failure
# inside it makes the pipeline (and, via set -e, this script) exit
# non-zero before anything staged is installed.

if [ -f "$STAGE/.install-list" ]; then
  while read -r rel; do
    mkdir -p "$ROOT/$(dirname "$rel")"
    mv "$STAGE/$rel" "$ROOT/$rel"
    echo "Installed: $rel"
  done < "$STAGE/.install-list"
  echo "All weights downloaded and verified against CHECKSUMS.sha256."
else
  echo "All weights already present and verified; nothing to download."
fi
