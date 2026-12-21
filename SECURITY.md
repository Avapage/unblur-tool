# Security Policy

## Supported versions

Only the latest published release is supported. Older releases do
not receive fixes; update to the newest APK from the releases page.

## Reporting a vulnerability

Open an issue in this repository, or use GitHub's private
vulnerability reporting if it is enabled. Please include the app
version, your Android version, and steps to reproduce. There is no
bug bounty; this is a personal open source project.

## Design notes

- The Android app declares **no permissions** and contains **no
  network code**. The attack surface is image decoding and local
  inference.
- AI model files are fetched at build time by CI and verified
  against pinned SHA-256 hashes before they enter the APK. A
  mismatch fails the build.
- Release APKs since v0.9.0 are signed with the project's permanent
  keystore. Signing certificate SHA-256:
  `96:AA:80:6E:98:F9:04:05:31:FC:78:90:D7:AA:B6:41:37:71:EB:29:0E:DB:4E:5C:EB:A5:60:75:58:F9:37:49`.
  An APK signed with any other certificate did not come from this
  project, and Android will refuse to install it over a genuine
  copy.
- The Python CLI never downloads model weights. The optional AI
  lane only loads files you place in `models/` yourself. Only use
  weights from sources you trust: model files are data, but
  malicious files can exploit parser bugs in any runtime.
