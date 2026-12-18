# Working on Piston

Rules and commands for anyone changing this repo, people and coding agents alike (Claude Code reads it through `CLAUDE.md`, Codex reads it directly). What the app does and how it is laid out is in `README.md`; read it first.

## Map

- `src/main.rs`: the whole Rust side. The model list (`MODELS`, `Model::tag`, `Model::download_size`), running the Python backends, progress parsing, saving results, settings, the snapshot and autorun hooks, unit tests at the end.
- `ui/piston.slint`: the whole interface. Sizes are the Figma values divided by two (`Frame 62.svg`, `Frame 60.png`).
- `backend/`: Python side. `run.py` (MSST models and chains), `uvr_infer.py` (audio-separator, VR models), `deformer_infer.py` (Meta's DeFormer), `ensemble_run.py`, `fetch_models.py` (download list with sizes and SHA-256), `configs/` (model YAMLs), `requirements.txt` (pinned, torch is installed by `setup.ps1`).
- `work/` (not in git): the venv and the MSST and DeFormer sources, made by `setup.cmd`. Both stay unmodified; change behaviour in `backend/` instead.

A model is listed in three places that must agree: `MODELS` in `src/main.rs`, `MODELS` in `backend/run.py` (or `STEMS` in `backend/uvr_infer.py`, `MODELS` in `backend/deformer_infer.py`) and the download list in `backend/fetch_models.py`. Download sizes live in both `fetch_models.py` and `Model::download_size`.

## Commands (Windows)

```bat
setup.cmd                          :: once: Python venv + MSST source in work\
build.cmd                          :: debug build, target\debug\msst-gui.exe
build.cmd --release                :: release build
```

Tests run inside the MSVC environment that `build.cmd` sets up:

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cargo test --locked
work\msst-env\Scripts\python -m py_compile backend\run.py backend\uvr_infer.py backend\deformer_infer.py backend\ensemble_run.py backend\fetch_models.py
```

CI (`.github/workflows/ci.yml`) builds and tests on Windows and macOS for every pull request and compiles the Python files. It has no GPU, so it never runs a model.

## Checking a change

- **Interface**: render the window offscreen with the snapshot hook (`tools\snap.cmd shots\now.bmp 1 693x833`, `PISTON_SNAPSHOT_OPEN=setup|settings` for the startup screen or the gear popup) and look at the image. Never take a screenshot of the real screen or a window on it: it captures whatever else is open, including private chats. Attach the snapshot (as PNG) to the pull request.
- **Backends**: run the debug build with `PISTON_AUTORUN=<audio file>` (see Debugging a run in `README.md`) and set `PISTON_RESULTS_DIR` to a temporary folder, so test stems stay out of the real results folder. A short clip is enough. Say in the pull request which models you ran and whether you listened to the result.
- Keep `README.md` in step with what you change.

## Conventions

- Labels and buttons are English; status messages in the status line are Russian. Keep both styles.
- Flat layout, no cards inside cards; the layout must work from 480 px wide to a maximised window.
- Don't add windows or dialogs for things that can happen inline: the goal is stem separation with as few steps as possible.
- Pinned versions stay pinned: Slint `=1.15.1`, Rust from `rust-toolchain.toml`, `cargo --locked`, Python from `backend/requirements.txt`. Change one only when the pull request needs it, and say why.
- Never commit build output, `Piston.exe`, `work/`, models or audio (`.gitignore` covers them).

## Pull requests

One topic per pull request, on a branch, with a description of what changed and how you checked it (commands, snapshots, models run). Leave unrelated reformatting out of the diff.

## macOS port

Piston only works on Windows so far. The Rust code compiles on macOS (CI checks it), but these spots still do Windows things:

| Where | Windows today | macOS needs |
| --- | --- | --- |
| `kill_tree` in `src/main.rs` | `taskkill /T /F` ends the Python process tree | start the backend in its own process group (`CommandExt::process_group(0)`) and signal the group |
| `settings_file` | `%APPDATA%\Piston\settings.txt` | `~/Library/Application Support/Piston/settings.txt` |
| `App::new`, results default | `%USERPROFILE%\Music\Piston` | `~/Music/Piston` |
| `hide_folder` | `attrib +h` on `.piston` | nothing: a leading dot already hides it |
| `select_in_explorer`, `open_folder` | `explorer.exe /select,` | `open -R <file>`, `open <folder>` |
| `ui/piston.slint` `default-font-family` | Segoe UI | a font that exists on macOS; check the spacing in a snapshot |
| `build.cmd`, `tools/*.cmd` | MSVC environment | plain `cargo build`; shell versions of the snap scripts |
| `setup.ps1` | uv venv, torch 2.8 + cu126 | a `setup.sh`: torch from PyPI (MPS on Apple Silicon), same `requirements.txt` if it resolves |
| `backend/run.py` | stops when `torch.cuda` is missing; `torch.cuda.mem_get_info`, `OutOfMemoryError` | pick `mps` (or `cpu`) and skip the CUDA-only calls; check every model on MPS by ear |
| `backend/uvr_infer.py` | audio-separator on CUDA, autocast off | check that the VR models give sound on MPS |
| `backend/deformer_infer.py` | stops without CUDA; picks fp32 or bf16 by compute capability | `mps` device and a precision that works there; check by ear |

`python()` in `src/main.rs` already looks for `work/msst-env/bin/python` outside Windows. Intel Macs have no GPU torch can use, so separation there runs on the CPU and takes tens of minutes per song.
