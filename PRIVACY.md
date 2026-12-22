# Privacy Policy

Last updated: 2026-12-22. Applies to the Unblur Tool Android app
and the Python CLI in this repository.

## The short version

Unblur Tool collects no data. It has no server, no account, no
analytics, no advertising and no crash reporting. Your photos are
processed on your own device and never leave it.

## Android app

- **No INTERNET permission.** The app manifest declares no
  permissions at all, and the app contains no network code. It
  cannot upload anything, in airplane mode or otherwise.
- **Photos you pick** are opened through the system document picker,
  which grants access to that one image only. The image is decoded
  and processed in memory on the device. EXIF orientation is read
  locally so rotated photos display and save upright.
- **Saved results** are written as new JPEG files to
  `Pictures/UnblurTool` through MediaStore. Originals are never
  modified or overwritten. Saved files do not copy the original
  EXIF block, so location and camera metadata from the source
  photo are not carried into the result.
- **AI models** are files bundled inside the APK. Inference runs
  locally through ONNX Runtime. No image, result or usage data is
  sent to the model authors or to anyone else.
- **No identifiers.** The app does not read device identifiers,
  contacts, location, or any other personal data, and stores no
  user profile. The only value stored on the device is your
  acceptance of the terms of use, kept in app-private storage
  with backup disabled. Uninstalling the app removes it
  completely; saved
  result images remain in your gallery because they are your files.

## Python CLI

The CLI reads the input file you name, writes the output file you
name, and does nothing else. It makes no network requests. Model
weights for the optional AI lane are files you place in `models/`
yourself; the CLI never downloads them.

## Children

The app collects no data from anyone, including children.

## Data safety summary

For store listings that ask: data collected, none. Data shared,
none. Data encrypted in transit, not applicable (nothing is
transmitted). Data deletion, not applicable (nothing is stored by
the developer).

## Changes and contact

Changes to this policy are committed to this file in the public
history of the repository. Questions or concerns: open an issue in
this repository.
