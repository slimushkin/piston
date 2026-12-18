# Пистон

Windows desktop app built with Slint, Skia and Segoe UI. It calls the existing `run.py` wrapper for MSST models, the local UVR backend (`uvr_infer.py`) for UVR models and `deformer_infer.py` for Meta's DeFormer. Separation needs an NVIDIA GPU (CUDA 12.6); macOS is not supported yet (see `AGENTS.md`).

## Setup

```bat
git clone <repo url> piston
cd piston
setup.cmd            :: Python 3.12 venv with torch + CUDA, MSST and DeFormer source (about 4 GB in work\)
build.cmd --release  :: or take Piston.exe from a release and put it next to backend\
```

`setup.cmd` runs `setup.ps1`: it installs [uv](https://docs.astral.sh/uv/) if needed, creates `work\msst-env` from `backend\requirements.txt` plus torch 2.8 (cu126) and downloads ZFTurbo MSST and Meta's DeFormer at the commits pinned in the script. Running it again only fixes what is missing. Models are fetched from the app (**Download all**, 3.7 GB). Building needs Rust (rustup picks 1.99.1 from `rust-toolchain.toml`) and the MSVC 2022 Build Tools.

Pull requests are welcome; `AGENTS.md` has the rules and commands for people and coding agents.

## Run

Launch the executable, add or drop audio files, choose what to split or pick models (Shift-click selects a range and runs them in a row), then press **Split audio**. While it runs the status line shows the stage, overall progress and time left, and the button becomes **Stop** (it ends the Python process tree; closing the window does the same). **Open last result** opens the results folder with the first saved stem selected, **Open last session** opens the Python output of the session. The gear button changes the MSST, models and results folders.

On first launch a startup screen asks for two folders, prefilled with the defaults below: **Models** (with a note on how many models are already there and how much Download all would fetch) and **Results**. Continue saves them to `%APPDATA%\Piston\settings.txt`; until then the screen shows on every launch. Changes made later with the gear button are saved there too.

## Results

Stems land directly in the results folder (default `Music\Piston` in the user profile) as `<track>_<stem>.wav`, for example `Кубрик_vocals.wav`, `Кубрик_instrumental.wav`, `Кубрик_lead_vocal.wav`. An existing file is never overwritten: the new one becomes `Кубрик_vocals (2).wav`. When several models in one Split produce the same stem, each gets the model tag (`Кубрик_vocals_leap.wav`, `Кубрик_vocals_viperx.wav`) and the ensemble result keeps the plain name. The tags are `Model::tag` in `src/main.rs`.

The backends write their run folders (`<NNN>/<track>/<stem>.wav` plus `run.json`, configs, `validation.json`) into the hidden `.piston` folder inside the results folder, so moving the stems out is a rename on the same drive. When the Split session ends (done, stopped or failed) Piston moves out the stems of every finished run and deletes the run folder; the paths are listed in Open last session as `Saved: …`.

Everything needed to run lives in this folder:

```
Piston.exe           release build (copy of target\dist\release\msst-gui.exe), not in git
setup.ps1            creates work\ (setup.cmd runs it)
backend\             run.py (MSST), uvr_infer.py (audio-separator), deformer_infer.py, ensemble_run.py, fetch_models.py
backend\configs\     YAML configs of the models (copied into the models folder on download)
backend\results\     run folders from running run.py by hand (Piston passes --output)
work\msst-env\       Python 3.12 venv, torch 2.8 + CUDA 12.6 (made by setup.ps1, not in git)
work\msst-source\    ZFTurbo MSST, unmodified (commit in work\source-commit.txt, not in git)
work\deformer-source\ Meta's DeFormer, unmodified (commit in work\deformer-commit.txt, not in git)
work\jobs\           staged inputs of runs
```

Models stay in `E:\models` when that folder exists, otherwise in `models` next to `backend`; the startup screen, the gear button or `PISTON_MODELS_DIR` changes it (`PISTON_RESULTS_DIR` does the same for results; both variables win over the saved settings). The GUI looks for `run.py` in `MSST_ROOT`, then in `backend` next to the executable or any folder above it; Python is `work\msst-env` next to `backend` (or two levels up).

## Models download

Models that are not downloaded show their size in the Model list, and **Download all · 3.7 GB** appears next to the Model heading. If a selected model is missing, the main button reads **Download & split** (or **Download models** without audio): it fetches just those models, then splits. Progress and Stop work as for a run.

`fetch_models.py` downloads into `<file>.part`, resumes it after Stop or a dropped connection, checks SHA-256 and only then renames the file. Sources: Leap Xe from Hugging Face `pcunwa/BS-Roformer-Leap`, SW Fixed from `enerjazzer/BS-ROFO-SW-Fixed`, ViperX, BVE-4B, 6_HP Karaoke and MelBand Karaoke from the UVR release `TRvlvr/model_repo`, Karaoke anvuew from `anvuew/karaoke_bs_roformer`, Karaoke frazer & becruily from `becruily/bs-roformer-karaoke`, Dereverb from `anvuew/dereverb_bs_roformer` (anvuew models are GPL-3.0), DeFormer-S from `facebook/DeFormer` (code and weights CC-BY-NC 4.0: non-commercial use only). Sizes are listed both in `fetch_models.py` and `Model::download_size` in `src/main.rs`; change them together. It uses the certifi CA bundle because Python's OpenSSL does not fetch GitHub's intermediate certificate.

## Ensemble

Shift-select two or more models that share a stem and pick a method next to **Ensemble mode** (Average, Median, Min spec, Max spec). After the models finish, `ensemble_run.py` (next to `run.py`) combines the matching stems with the MSST ensemble code; the combined stems are saved under the plain names (see Results). Stems that match: vocals (Leap Xe, ViperX, SW Fixed), instrumental (Leap Xe, ViperX), lead vocal and karaoke (Karaoke anvuew, Karaoke frazer & becruily, MelBand Karaoke, 6_HP Karaoke); DeFormer-S shares vocals, drums, bass and piano with SW Fixed (vocals also with Leap Xe and ViperX). Karaoke anvuew + frazer & becruily with Average is the strongest karaoke pair on the MVSep leaderboard (lead vocal SDR 10.36 against 10.23 and 10.10 alone, 9.33 for MelBand, 6.35 for 6_HP). The list is disabled when the selected models have nothing in common.

## Backends

MSST models and MelBand RoFormer Karaoke run through `run.py`; BVE-4B and 6_HP Karaoke run through `uvr_infer.py` (audio-separator) with autocast off, because FP16 makes these VR models return silence on the GTX 1660 SUPER. audio-separator also returned silence for the MelBand karaoke checkpoint, which is why it moved to MSST.

All backends write `<NNN>/<track>/<stem>.wav` with the stem names Piston shows (`uvr_infer.py` renames the separator's Vocals/Instrumental, `run.py` renames per `RENAME`), so the ensemble and the export treat every model alike. Karaoke models write `lead_vocal.wav` (the lead singer) and `karaoke.wav` (the rest, backing vocals included); BVE-4B writes `backing_vocals.wav` and `without_backing_vocals.wav`. Dereverb writes `dry.wav` and `reverb.wav`; it is trained for vocals. **Dry vocal** in What to split runs a chain in one Python process (`run.py dry-vocal`): Leap Xe, then Dereverb on its vocals, so one run gives `vocals`, `instrumental`, `dry` and `reverb`. Chains are listed in `CHAINS` in `run.py`.

**DeFormer-S** (`deformer_infer.py`, row **Strings & wind** in What to split) splits into 12 instrument families: `drums`, `bass`, `vocals`, `piano`, `acoustic_guitar`, `electric_guitar`, `wind`, `pitched_percussion`, `keys`, `sitar`, `effects`, `strings`. A stem more than 50 dB below the mix is an instrument the track does not have and is not saved (the log lists them). Its strength is what the other models lack (strings, wind, acoustic vs electric guitar); for vocals, drums and bass Leap Xe and SW Fixed are better. It is slow: on a GTX 1660 SUPER (6 GB) a track takes about 12 times its length, one 4 s window every 23 s at half overlap. DeFormer-M (152.5M parameters) does not fit into 6 GB and is not offered.

The DeFormer source in `work\deformer-source` stays unmodified; `deformer_infer.py` patches it at run time so it runs on 6 GB Turing cards: the body runs in fp32 instead of bf16 on cards below compute capability 8 (GTX 16xx and RTX 20xx have no bf16, and fp16 gives NaN), attention, MLP and the decoder run in slices sized from the free memory, and attention is limited to the flash and memory-efficient kernels. Cards with bf16 (RTX 30xx and newer) keep the model's own bf16; that path is not tested yet.

## Build

Needs Rust 1.99.1 (pinned in `rust-toolchain.toml`) and the MSVC 2022 Build Tools (Skia does not link with MSVC 2019). `build.cmd` sets up the MSVC environment:

```bat
build.cmd            :: debug, target\debug\msst-gui.exe
build.cmd --release  :: release, no console window
```

The icon is `assets/icon.svg` (the logo on a white tile). The window takes it straight from the SVG; the exe gets `assets/piston.res`, which `build.rs` hands to the linker, so a build needs no resource compiler. After changing the icon, regenerate and commit both files:

```bat
work\msst-env\Scripts\python tools\make_icon.py          :: icon.svg -> assets\piston.ico
rc /nologo /fo assets\piston.res assets\piston.rc        :: inside the MSVC environment
```

## Design

The layout follows the Figma frame `Frame 62.svg` / `Frame 60.png` (exported @2x, 1386 × 1665). All sizes in `ui/piston.slint` are the Figma values divided by two; the window opens at 693 × 833. Above 1200 × 1000 the whole interface scales by 1.2; below 600 px wide the columns stack.

To compare the build with the mockup:

```bat
build.cmd
tools\snap.cmd shots\now.bmp            :: renders the window at 2x with the sample track
work\msst-env\Scripts\python tools\compare.py shots\now.bmp shots\now   :: side-by-side, blend and diff PNGs
tools\snap-all.cmd                      :: 1x, compact, maximised and short windows
set PISTON_SNAPSHOT_OPEN=setup          :: snap the startup screen instead (settings: the gear popup)
```

`tools/compare.py` needs Pillow (the MSST environment has it).

## Debugging a run

`PISTON_AUTORUN=<file>` starts the debug build, adds the file and presses Split with no clicks; every status change is printed to stderr and the app quits when the run ends. `PISTON_AUTORUN_MODEL=<n>` picks the model (index in the Model list, default 0, or a range such as `4-5`), `PISTON_AUTORUN_ENSEMBLE=<n>` the ensemble method (1 = Average), `PISTON_AUTORUN_STOP=<seconds>` presses Stop. `PISTON_AUTORUN=download` presses Download all instead; set `PISTON_RESULTS_DIR` to keep test stems out of the real results folder; with `PISTON_MODELS_DIR` pointing at a test folder this checks downloads without touching the real models.

```bat
set PISTON_AUTORUN=C:\audio\clip.wav
target\debug\msst-gui.exe
```
