#!/bin/bash
# download-ios-frameworks.sh
# Downloads the official prebuilt LiteRT-LM iOS framework (CLiteRTLM.xcframework)
# directly from the google-ai-edge/LiteRT-LM releases. The podspec runs it, so
# `pod install` fetches the framework.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# The release-time guardrail reads the same values from scripts/framework-source.js.
RELEASE_URL="$(node -p "require('$SCRIPT_DIR/framework-source').ASSET_URL")"
SHA256="$(node -p "require('$SCRIPT_DIR/framework-source').ASSET_SHA256")"
OUTPUT_DIR="$(node -p "require('$SCRIPT_DIR/framework-source').FRAMEWORKS_DIR")"
PINNED_TAG="$(node -p "require('$SCRIPT_DIR/framework-source').FRAMEWORK_TAG")"
# Records the engine tag the framework came from, so an update replaces it
STAMP_FILE="$OUTPUT_DIR/.engine-tag"

# Skip only if the framework present matches the pinned engine tag
if [ -d "$OUTPUT_DIR/CLiteRTLM.xcframework" ]; then
  if [ "$(cat "$STAMP_FILE" 2>/dev/null)" = "$PINNED_TAG" ]; then
    echo "[LiteRT-LM] iOS CLiteRTLM.xcframework ($PINNED_TAG) already present, skipping download."
    exit 0
  fi
  echo "[LiteRT-LM] Installed framework is not $PINNED_TAG — replacing it."
fi

echo "[LiteRT-LM] Downloading prebuilt iOS engine (100 MB) from Google's release:"
echo "   ${RELEASE_URL}"

TMP_ZIP="$PROJECT_ROOT/.ios-frameworks-tmp.zip"

if curl -fsSL -o "$TMP_ZIP" "$RELEASE_URL" && echo "$SHA256  $TMP_ZIP" | shasum -a 256 -c -; then
  echo "[LiteRT-LM] Download successful, extracting to $OUTPUT_DIR..."
  rm -rf "$OUTPUT_DIR"
  unzip -q "$TMP_ZIP" -d "$OUTPUT_DIR"
  echo "$PINNED_TAG" > "$STAMP_FILE"
  rm -f "$TMP_ZIP"
  echo "[LiteRT-LM] ✅ iOS frameworks successfully installed."
  exit 0
else
  rm -f "$TMP_ZIP"
  echo "Error: Failed to download the LiteRT-LM iOS framework from ${RELEASE_URL}, or its SHA-256 isn't ${SHA256}"
  exit 1
fi
