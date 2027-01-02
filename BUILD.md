# Building EroMangaDecensor v3.1

[Back to the editor guide](README.md) · [简体中文构建说明](docs/Build.zh-CN.txt)

## Windows x64

Use 64-bit Python 3.12 with Tk. Run these commands from the repository root in PowerShell. Using the environment's interpreter directly avoids a dependency on the shell activation policy.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-build.txt
& $py src/EroMangaDecensor.py --version
& $py run_checks.py
& $py build_windows.py
& $py run_checks.py --exe .\dist\EroMangaDecensor-v3.1.exe
```

Use `requirements.txt` for editing or running the application without building the executable. The build requirements include those runtime dependencies. The build script packages six model archives, including `context.npz`, along with the application icon, license and notices. Do not rename or move individual modules before building.

The regression runner uses temporary profiles and synthetic examples. GUI tests require a desktop session. To run a smaller group, use `python run_checks.py migration locales dark_rim release` in the environment. The last command above exercises the packaged executable, including single-page PNG and multi-page lossless WebP export. Use a clean directory for each build.

## Command line

The examples use `$py` from the build instructions, an existing `page.png` or `Pages` folder and new destinations. Set `--algorithm` to `flat`, `halftone` or `color`. A fresh profile uses `flat`. A box with an explicit algorithm keeps its choice. To resume an export, omit `--algorithm` and use the saved batch settings.

```powershell
# Open a book in the editor for review.
& $py src/EroMangaDecensor.py --book ".\Pages" --algorithm halftone

# Detect on a single page, then open the proposals for inspection.
& $py src/EroMangaDecensor.py ".\page.png" --algorithm halftone --scan-only ".\marks.json"
& $py src/EroMangaDecensor.py ".\page.png" --marks ".\marks.json"

# Direct export uses exactly the marks file named here.
& $py src/EroMangaDecensor.py --export ".\page.png" --marks ".\marks.json" --algorithm halftone --format png -o ".\Result"

# Detect regions on a color page and save a new marks file.
& $py src/EroMangaDecensor.py ".\page.png" --algorithm color --scan-only ".\color-marks.json"

# Resume pending pages in a previously exported batch.
& $py src/EroMangaDecensor.py --export --resume ".\BookOutput\batch.json" -j 2
```

`--scan-only` creates a new JSON file and refuses an existing destination. Edits in the GUI are saved to the local library. To use reviewed drafts, run **Restore & export** from the editor. `--resume` keeps the batch settings. Keep the full output tree and original inputs available.

## Project map

Runtime modules and assets live in `src/`. Regression scripts live in `tests/`, model development scripts in `training/` and pipeline references in `docs/`. Use `run_checks.py` from the root to set the module path automatically.

| Area | Files |
| --- | --- |
| Entry point and identity | `EroMangaDecensor.py`, `app_info.py` |
| Editor and batch window | `clean_beta.py`, `batch_window.py` |
| Detection and review | `auto_select.py`, `bar_rank.py`, `bar_review.py`, `bar_context.py`, [model notes](MODELS.md) |
| Restoration | `algorithms.py`, `repair.py`, [halftone processing](docs/Halftone.md), [automatic edge measurement](docs/Bordered.md) and `color_restore.py` |
| Pixel history | `pixel_inspector.py` |
| Saved drafts and batch results | `bookstore.py`, `annotations.py`, `clean_batch.py` |
| Translations | `ui_locale.py`, `messages.py` |
| Tests | `run_checks.py` lists the release suite. Additional `test_*.py` files include parameterized development benchmarks. |

For a separate test profile, set `MANGADECENSOR_PREFS_DIR` to an empty directory before launch. This also skips migration. `MANGADECENSOR_LANG` accepts `en`, `zh` or `ja`. The variable names are retained for compatibility with existing scripts.

See [Contributing](CONTRIBUTING.md) before sharing a reproduction or patch.
