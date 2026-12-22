# Release notes

One file per release tag, named after the tag (for example
`v0.12.0.md`). The release workflow publishes it as that
release's description; without a file it falls back to a
generic description. Write the file before tagging.

Format: a `## Unblur Tool vX.Y.Z: short title` heading, two to
four bullets on what changed, then the standard install footer.
Keep it short.

Canonical install footer:

    ---
    **Install:** download the APK below (Android 10+). First
    launch asks you to accept the terms of use. Installs over
    v0.9.0 and newer; coming from v0.8.0 or older, uninstall
    once first. 100% offline, no INTERNET permission,
    originals never overwritten. [README](../../) ·
    [Privacy](../../blob/main/PRIVACY.md)

Any material edit to TERMS.md or PRIVACY.md must bump
TERMS_VERSION in MainActivity.kt in the same release, so the
consent gate asks again.
