# Contributing

Use a small synthetic example to report issues. Include the Windows version, build, file format, relevant settings, steps and expected result. Remove identifying details from logs. Please omit original comics, local paths, batch manifests, databases and training data.

Use a separate branch, keep originals read-only and add a regression test for changes. Run `python run_checks.py` on Windows. To run a subset, try `python run_checks.py locales migration small_tone`. Use an interactive desktop for GUI tests. Check compatibility with existing drafts and partially completed batches.

Submit only work you have permission to distribute under [GPL-3.0-only](LICENSE).
