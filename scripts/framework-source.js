/**
 * framework-source.js
 *
 * Single source of truth for the prebuilt iOS framework artifact, shared by
 * scripts/download-ios-frameworks.sh (which the podspec runs) and
 * scripts/check-framework-release.js, so the asset name, tag, and URL can never
 * drift between the install path and the release-time guardrail.
 *
 * The artifact is Google's canonical LiteRT-LM release (NOT a per-version
 * re-host of this package), pinned to the LiteRT-LM **engine** version
 * (`litertLm.iosGitTag` in package.json), NOT this wrapper's npm version. So:
 *   - patch releases of this wrapper reuse the same framework (no re-upload),
 *   - there is no per-release asset for the maintainer to forget to upload,
 *   - the guardrail checks the exact URL consumers fetch.
 *
 * Override the host/asset (e.g. to point at a private mirror) via env vars:
 *   LITERT_FRAMEWORK_REPO   (default: google-ai-edge/LiteRT-LM)
 *   LITERT_FRAMEWORK_ASSET  (default: CLiteRTLM.xcframework.zip)
 *   LITERT_FRAMEWORK_SHA256 (default: `litertLm.iosSha256` in package.json;
 *                            needed for a build of your own)
 */

const path = require('path');
const packageJson = require('../package.json');

/** GitHub repo that hosts the framework release asset. */
const GITHUB_REPO = process.env.LITERT_FRAMEWORK_REPO || 'google-ai-edge/LiteRT-LM';

/** Release asset filename. Must match the file on the GitHub release. */
const ASSET_NAME = process.env.LITERT_FRAMEWORK_ASSET || 'CLiteRTLM.xcframework.zip';

/** Release tag the asset lives under — the LiteRT-LM engine git tag, e.g. "v0.12.0". */
const FRAMEWORK_TAG = packageJson.litertLm.iosGitTag;

/** SHA-256 of the asset. Upstream can replace a release's files, so the tag alone doesn't pin them. */
const ASSET_SHA256 = process.env.LITERT_FRAMEWORK_SHA256 || packageJson.litertLm.iosSha256;

/**
 * Where the framework goes. Expo's fingerprint, which decides whether an
 * over-the-air update fits a build, skips ios/Pods: in another folder the same
 * app would have one fingerprint before `pod install` and another after it.
 */
const FRAMEWORKS_DIR = path.resolve(__dirname, '..', 'ios', 'Pods');

/** Fully-resolved download URL for the framework zip. */
const ASSET_URL = `https://github.com/${GITHUB_REPO}/releases/download/${FRAMEWORK_TAG}/${ASSET_NAME}`;

module.exports = {
  ASSET_NAME,
  ASSET_SHA256,
  ASSET_URL,
  FRAMEWORK_TAG,
  FRAMEWORKS_DIR,
};
