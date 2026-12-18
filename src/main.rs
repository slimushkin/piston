#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use slint::winit_030::{winit::event::WindowEvent, EventResult, WinitWindowAccessor};
use slint::{ComponentHandle, ModelRc, SharedString, Timer, TimerMode, VecModel};
use std::{cell::RefCell, rc::Rc};
slint::include_modules!();

use std::collections::VecDeque;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::Duration;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Model {
    LeapVocals,
    Viperx,
    SixStems,
    Instrumental,
    UvrBve,
    UvrKaraoke,
    MelBandKaraoke,
    KaraokeAnvuew,
    KaraokeBecruily,
    Dereverb,
    /// Meta's DeFormer-S: 12 instrument-family stems (`deformer_infer.py`).
    DeformerS,
    /// Leap Xe, then Dereverb on its vocals (the Dry vocal task).
    DryVocal,
}

impl Model {
    fn cli_name(self) -> &'static str {
        match self {
            Self::LeapVocals => "vocals",
            Self::Viperx => "viperx",
            Self::SixStems => "stems",
            Self::Instrumental => "instrumental",
            Self::UvrBve => "bve",
            Self::UvrKaraoke => "karaoke",
            Self::MelBandKaraoke => "roformer-karaoke",
            Self::KaraokeAnvuew => "karaoke-anvuew",
            Self::KaraokeBecruily => "karaoke-becruily",
            Self::Dereverb => "dereverb",
            Self::DeformerS => "deformer-s",
            Self::DryVocal => "dry-vocal",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::LeapVocals => "Leap Xe",
            Self::Viperx => "BS-RoFormer ViperX",
            Self::SixStems => "SW Fixed",
            Self::Instrumental => "Leap Xe · Instrumental",
            Self::UvrBve => "BVE-4B",
            Self::UvrKaraoke => "6_HP Karaoke",
            Self::MelBandKaraoke => "MelBand Karaoke",
            Self::KaraokeAnvuew => "Karaoke anvuew",
            Self::KaraokeBecruily => "Karaoke frazer & becruily",
            Self::Dereverb => "Dereverb anvuew",
            Self::DeformerS => "DeFormer-S",
            Self::DryVocal => "Leap Xe → Dereverb",
        }
    }

    /// Suffix that tells apart the same stem from several models in one run.
    fn tag(self) -> &'static str {
        match self {
            Self::LeapVocals => "leap",
            Self::Viperx => "viperx",
            Self::SixStems => "sw",
            Self::Instrumental => "leap-inst",
            Self::UvrBve => "bve",
            Self::UvrKaraoke => "6hp",
            Self::MelBandKaraoke => "melband",
            Self::KaraokeAnvuew => "anvuew",
            Self::KaraokeBecruily => "becruily",
            Self::Dereverb => "dereverb",
            Self::DeformerS => "deformer",
            Self::DryVocal => "leap-dereverb",
        }
    }

    fn description(self) -> &'static str {
        match self {
            Self::LeapVocals => "All vocals · Instrumental",
            Self::Viperx => "All vocals · Instrumental",
            Self::SixStems => "Vocals · Drums · Bass · Guitar · Piano · Other",
            Self::Instrumental => "Instrumental",
            Self::UvrBve => "Backing vocals · Rest of mix",
            Self::UvrKaraoke => "Lead vocal · Karaoke mix with backing vocals",
            Self::MelBandKaraoke | Self::KaraokeAnvuew | Self::KaraokeBecruily => {
                "Lead vocal · Karaoke mix with backing vocals"
            }
            Self::Dereverb => "Dry sound · Reverb · Works best on vocals",
            Self::DeformerS => "12 stems: Strings · Wind · Guitars · Keys… · Slow",
            Self::DryVocal => "Dry vocal · Reverb · Instrumental",
        }
    }

    fn model_files(self) -> (&'static str, &'static str) {
        match self {
            Self::LeapVocals => ("bs_leap_xe_voc.ckpt", "leap_xe_config_voc.yaml"),
            Self::Viperx => (
                "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
                "model_bs_roformer_ep_317_sdr_12.9755.yaml",
            ),
            Self::SixStems => ("BS-Rofo-SW-Fixed.ckpt", "BS-Rofo-SW-Fixed.yaml"),
            Self::Instrumental => ("bs_leap_xe_inst.ckpt", "leap_xe_config_inst.yaml"),
            Self::UvrBve => ("UVR-BVE-4B_SN-44100-1.pth", ""),
            Self::UvrKaraoke => ("6_HP-Karaoke-UVR.pth", ""),
            Self::MelBandKaraoke => (
                "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
                "config_mel_band_roformer_karaoke.yaml",
            ),
            Self::KaraokeAnvuew => ("karaoke_bs_roformer_anvuew.ckpt", "karaoke_bs_roformer_anvuew.yaml"),
            Self::KaraokeBecruily => (
                "bs_roformer_karaoke_frazer_becruily.ckpt",
                "config_karaoke_frazer_becruily.yaml",
            ),
            Self::Dereverb => (
                "dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt",
                "dereverb_bs_roformer_anvuew.yaml",
            ),
            Self::DeformerS => ("deformer_s.pt", ""),
            // A chain has no files of its own; see `parts`.
            Self::DryVocal => ("", ""),
        }
    }

    /// The models whose files a run needs: itself, or each stage of a chain.
    fn parts(self) -> &'static [Model] {
        match self {
            Self::DryVocal => &[Self::LeapVocals, Self::Dereverb],
            Self::LeapVocals => &[Self::LeapVocals],
            Self::Viperx => &[Self::Viperx],
            Self::SixStems => &[Self::SixStems],
            Self::Instrumental => &[Self::Instrumental],
            Self::UvrBve => &[Self::UvrBve],
            Self::UvrKaraoke => &[Self::UvrKaraoke],
            Self::MelBandKaraoke => &[Self::MelBandKaraoke],
            Self::KaraokeAnvuew => &[Self::KaraokeAnvuew],
            Self::KaraokeBecruily => &[Self::KaraokeBecruily],
            Self::Dereverb => &[Self::Dereverb],
            Self::DeformerS => &[Self::DeformerS],
        }
    }

    /// Size of the checkpoint in bytes, as `fetch_models.py` downloads it. A file of
    /// another size counts as missing (an interrupted copy, a different version).
    fn download_size(self) -> u64 {
        match self {
            Self::LeapVocals => 267_796_851,
            Self::Viperx => 639_331_213,
            Self::SixStems => 699_412_152,
            Self::Instrumental => 267_798_769,
            Self::UvrBve => 223_650_277,
            Self::UvrKaraoke => 126_782_699,
            Self::MelBandKaraoke => 913_096_801,
            Self::KaraokeAnvuew => 204_486_925,
            Self::KaraokeBecruily => 204_436_907,
            Self::Dereverb => 204_496_717,
            Self::DeformerS => 184_163_829,
            Self::DryVocal => self.parts().iter().map(|part| part.download_size()).sum(),
        }
    }

    /// Bytes still to download into `models_dir` (0 when the checkpoints are there).
    fn bytes_missing(self, models_dir: &Path) -> u64 {
        self.parts()
            .iter()
            .filter(|part| {
                let path = models_dir.join(part.model_files().0);
                std::fs::metadata(path).map(|meta| meta.len()).ok() != Some(part.download_size())
            })
            .map(|part| part.download_size())
            .sum()
    }

    /// A checkpoint or config is not in `models_dir` yet.
    fn missing_in(self, models_dir: &Path) -> bool {
        self.bytes_missing(models_dir) > 0
            || self.parts().iter().any(|part| {
                let config = part.model_files().1;
                !config.is_empty() && !models_dir.join(config).is_file()
            })
    }

    fn overlap_values(self) -> &'static [u8] {
        match self {
            // DeFormer always overlaps its 4 s windows by half.
            Self::UvrBve | Self::UvrKaraoke | Self::DeformerS => &[],
            _ => &[2, 4, 8],
        }
    }

    /// Stems as `ensemble_run.py` names them; only equal names are combined.
    fn stems(self) -> &'static [&'static str] {
        match self {
            Self::LeapVocals | Self::Viperx => &["vocals", "instrumental"],
            Self::SixStems => &["vocals", "drums", "bass", "guitar", "piano", "other"],
            Self::Instrumental => &["instrumental"],
            Self::UvrBve => &["backing_vocals", "without_backing_vocals"],
            Self::UvrKaraoke | Self::MelBandKaraoke | Self::KaraokeAnvuew | Self::KaraokeBecruily => {
                &["lead_vocal", "karaoke"]
            }
            Self::Dereverb => &["dry", "reverb"],
            Self::DryVocal => &["vocals", "instrumental", "dry", "reverb"],
            // Stems that are silent in a track are not saved.
            Self::DeformerS => &[
                "drums",
                "bass",
                "vocals",
                "piano",
                "acoustic_guitar",
                "electric_guitar",
                "wind",
                "pitched_percussion",
                "keys",
                "sitar",
                "effects",
                "strings",
            ],
        }
    }

    fn backend(self) -> Backend {
        match self {
            Self::UvrBve | Self::UvrKaraoke => Backend::Uvr,
            Self::DeformerS => Backend::Deformer,
            _ => Backend::Msst,
        }
    }
}

/// The Python script a model runs through (all of them live in `backend`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Backend {
    /// `run.py`: MSST models and chains; the only one with TTA, precision and chunk settings.
    Msst,
    /// `uvr_infer.py`: audio-separator, VR models.
    Uvr,
    /// `deformer_infer.py`: Meta's DeFormer.
    Deformer,
}

impl Backend {
    fn script(self) -> &'static str {
        match self {
            Self::Msst => "run.py",
            Self::Uvr => "uvr_infer.py",
            Self::Deformer => "deformer_infer.py",
        }
    }
}

/// What the running Python process is doing.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Job {
    Model,
    Ensemble,
    Download,
}

/// "268 MB", "3.1 GB" (binary units, as Explorer shows them).
fn format_size(bytes: u64) -> String {
    let mb = bytes as f64 / 1024.0 / 1024.0;
    if mb >= 1000.0 {
        format!("{:.1} GB", mb / 1024.0)
    } else {
        format!("{} MB", mb.round())
    }
}

enum WorkerEvent {
    /// A finished output line (terminated by `\n`).
    Log(String),
    /// A tqdm progress redraw (terminated by `\r`); not kept in the log.
    Progress(String),
    Finished(Option<i32>),
}

/// Progress parsed from a tqdm line such as
/// `Processing audio chunks:  37%|███▋      | 326340/882000 [00:41<01:10,  7.9kit/s]`.
struct Progress {
    fraction: f32,
    remaining: Option<String>,
}

fn parse_progress(line: &str) -> Option<Progress> {
    let bar = line.find("%|")?;
    let digits = line[..bar].trim_end();
    let start = digits
        .rfind(|c: char| !c.is_ascii_digit() && c != '.')
        .map_or(0, |index| index + 1);
    let percent: f32 = digits[start..].parse().ok()?;
    let rest = &line[bar + 2..];
    // Bars with a total of 0 or 1 (file counters, BigShifts) say nothing useful.
    let (done, total_text) = rest.split('|').nth(1)?.trim().split(' ').next()?.split_once('/')?;
    let total: f64 = total_text.trim_end_matches(|c: char| !c.is_ascii_digit()).parse().ok()?;
    if total <= 1.0 || done.is_empty() {
        return None;
    }
    // tqdm rounds 99.95 % up to "100%" while MSST still has a last chunk to compute,
    // so use the exact counter when both numbers are plain (no k/M unit suffix).
    let percent = match (done.parse::<f64>(), total_text.parse::<f64>()) {
        (Ok(done), Ok(total)) => (done / total * 100.0) as f32,
        _ => percent,
    };
    let remaining = rest
        .split_once('<')
        .and_then(|(_, tail)| tail.split([',', ']']).next())
        .map(str::trim)
        .filter(|eta| !eta.is_empty() && *eta != "?")
        .map(str::to_owned);
    Some(Progress { fraction: (percent / 100.0).clamp(0.0, 1.0), remaining })
}

/// Drops ANSI escape sequences (tqdm moves the cursor with `ESC [ A`) and trims.
fn clean_line(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            if chars.next() == Some('[') {
                for c in chars.by_ref() {
                    if c.is_ascii_alphabetic() {
                        break;
                    }
                }
            }
        } else {
            out.push(c);
        }
    }
    out.trim().to_owned()
}

/// Kills the Python process and its children (the venv `python.exe` is only a
/// launcher that starts the real interpreter as a child).
fn kill_tree(pid: u32) {
    let mut command = Command::new("taskkill");
    command.args(["/PID", &pid.to_string(), "/T", "/F"]);
    command.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let _ = command.status();
}

/// The folders picked on the startup screen live in `%APPDATA%\Piston\settings.txt`.
fn settings_file() -> Option<PathBuf> {
    std::env::var_os("APPDATA").map(|dir| PathBuf::from(dir).join("Piston").join("settings.txt"))
}

/// Saved (models, results) folders; `None` before the startup screen was confirmed.
fn load_settings() -> Option<(Option<PathBuf>, Option<PathBuf>)> {
    let text = std::fs::read_to_string(settings_file()?).ok()?;
    let mut saved = (None, None);
    for line in text.lines() {
        match line.split_once('=') {
            Some(("models", path)) if !path.is_empty() => saved.0 = Some(PathBuf::from(path)),
            Some(("results", path)) if !path.is_empty() => saved.1 = Some(PathBuf::from(path)),
            _ => {}
        }
    }
    Some(saved)
}

fn save_settings(models: &Path, results: &Path) -> std::io::Result<()> {
    let file = settings_file().ok_or_else(|| std::io::Error::other("APPDATA is not set"))?;
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(file, format!("models={}\nresults={}\n", models.display(), results.display()))
}

/// `<folder>/<base>.wav`, or `<base> (2).wav` and so on when that file exists.
fn free_name(folder: &Path, base: &str) -> PathBuf {
    let mut path = folder.join(format!("{base}.wav"));
    let mut number = 2;
    while path.exists() {
        path = folder.join(format!("{base} ({number}).wav"));
        number += 1;
    }
    path
}

/// Moves a file, copying when the target is on another drive.
fn move_file(from: &Path, to: &Path) -> std::io::Result<()> {
    if std::fs::rename(from, to).is_err() {
        std::fs::copy(from, to)?;
        std::fs::remove_file(from)?;
    }
    Ok(())
}

/// Moves the stems of a finished run (`<NNN>/<track>/<stem>.wav`, as every backend
/// writes them) into `out` as `<track>_<stem><suffix>.wav`. The track name comes
/// from the original input, so Cyrillic names and dots survive.
fn export_run(
    run: &Path,
    files: &[PathBuf],
    out: &Path,
    suffix: &dyn Fn(&str) -> String,
) -> std::io::Result<Vec<PathBuf>> {
    std::fs::create_dir_all(out)?;
    let mut numbered: Vec<(usize, PathBuf)> = std::fs::read_dir(run)?
        .filter_map(Result::ok)
        .filter_map(|entry| Some((entry.file_name().to_str()?.parse().ok()?, entry.path())))
        .filter(|(_, path): &(usize, PathBuf)| path.is_dir())
        .collect();
    numbered.sort();
    let mut saved = Vec::new();
    for (index, folder) in numbered {
        for track_dir in std::fs::read_dir(&folder)?.filter_map(Result::ok).map(|entry| entry.path()) {
            if !track_dir.is_dir() {
                continue;
            }
            let track = index
                .checked_sub(1)
                .and_then(|i| files.get(i))
                .and_then(|file| file.file_stem())
                .or(track_dir.file_name())
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            let mut wavs: Vec<PathBuf> = std::fs::read_dir(&track_dir)?
                .filter_map(Result::ok)
                .map(|entry| entry.path())
                .filter(|path| path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("wav")))
                .collect();
            wavs.sort();
            for wav in wavs {
                let stem = wav.file_stem().unwrap_or_default().to_string_lossy().into_owned();
                let target = free_name(out, &format!("{track}_{stem}{}", suffix(&stem)));
                move_file(&wav, &target)?;
                saved.push(target);
            }
        }
    }
    Ok(saved)
}

/// Hides a folder in Explorer (the staging folder inside the results folder).
fn hide_folder(path: &Path) {
    let mut command = Command::new("attrib");
    command.arg("+h").arg(path).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let _ = command.status();
}

struct App {
    files: Vec<PathBuf>,
    model: Model,
    models_dir: PathBuf,
    /// Where the stems end up as `<track>_<stem>.wav`.
    results_dir: PathBuf,
    msst_dir: PathBuf,
    overlap: u8,
    tta: bool,
    fp32: bool,
    override_chunk: bool,
    chunk_seconds: u8,
    busy: bool,
    status: String,
    log: VecDeque<String>,
    result_dir: Option<PathBuf>,
    receiver: Option<Receiver<WorkerEvent>>,
    /// Process id of the running Python launcher, for Stop.
    child: Option<u32>,
    cancelled: bool,
    /// Progress of the current pass, 0..1, or negative when unknown.
    progress: f32,
    /// What the backend is doing right now ("Loading model", "37 % · 01:10 left").
    stage: String,
    /// Progress bars expected for the whole run (files × TTA passes); 0 if unknown.
    passes_total: usize,
    passes_done: usize,
    /// Fraction of the current bar, to notice when a new bar starts.
    bar: f32,
    /// When the first bar appeared; the overall time estimate is based on it.
    bars_started: Option<std::time::Instant>,
    job: Job,
}

impl App {
    fn new() -> Self {
        let msst_dir = find_msst_dir().unwrap_or_default();
        // E:\models is where the models already were; a fresh setup keeps them in
        // `models` next to `backend`, where Download puts them.
        let (saved_models, saved_results) = load_settings().unwrap_or_default();
        let models_dir = std::env::var_os("PISTON_MODELS_DIR").map(PathBuf::from).or(saved_models).unwrap_or_else(|| {
            let known = PathBuf::from("E:/models");
            match msst_dir.parent() {
                Some(app) if !known.is_dir() => app.join("models"),
                _ => known,
            }
        });
        let results_dir = std::env::var_os("PISTON_RESULTS_DIR")
            .map(PathBuf::from)
            .or(saved_results)
            .or_else(|| std::env::var_os("USERPROFILE").map(|home| PathBuf::from(home).join("Music").join("Piston")))
            .unwrap_or_else(|| msst_dir.join("results"));
        Self {
            files: Vec::new(),
            model: Model::LeapVocals,
            models_dir,
            results_dir,
            msst_dir,
            overlap: 4,
            tta: false,
            fp32: false,
            override_chunk: false,
            chunk_seconds: 8,
            busy: false,
            status: String::new(),
            log: VecDeque::new(),
            result_dir: None,
            receiver: None,
            child: None,
            cancelled: false,
            progress: -1.0,
            stage: String::new(),
            passes_total: 0,
            passes_done: 0,
            bar: 0.0,
            bars_started: None,
            job: Job::Model,
        }
    }

    /// Hidden folder in the results folder where the backends write their run folders;
    /// on the same drive, so moving the stems out is a rename, not a copy.
    fn staging_dir(&mut self) -> Option<PathBuf> {
        let dir = self.results_dir.join(".piston");
        if !dir.is_dir() {
            if let Err(error) = std::fs::create_dir_all(&dir) {
                self.status = format!("Не удалось создать папку результатов {}: {error}", self.results_dir.display());
                return None;
            }
            hide_folder(&dir);
        }
        Some(dir)
    }

    fn add_files(&mut self, paths: impl IntoIterator<Item = PathBuf>) {
        for path in paths {
            if path.is_file() && !self.files.contains(&path) {
                self.files.push(path);
            }
        }
    }

    fn start(&mut self) {
        if self.busy {
            return;
        }
        if self.files.is_empty() {
            self.status = "Сначала выбери один или несколько аудиофайлов.".into();
            return;
        }
        let backend = self.model.backend();
        if !self.msst_dir.join("run.py").is_file() {
            self.status = "Не найдена папка MSST. Укажи папку, где лежит run.py.".into();
            return;
        }
        if !self.msst_dir.join(backend.script()).is_file() {
            self.status =
                format!("Не найден {} рядом с run.py. Обнови папку backend из этого комплекта.", backend.script());
            return;
        }
        let Some(python) = self.python() else { return };
        let Some(staging) = self.staging_dir() else { return };
        for part in self.model.parts() {
            let (checkpoint_name, config_name) = part.model_files();
            for name in
                std::iter::once(checkpoint_name).chain((!config_name.is_empty()).then_some(config_name))
            {
                let path = self.models_dir.join(name);
                if !path.is_file() {
                    self.status = format!("Не найден файл модели: {}", path.display());
                    return;
                }
            }
        }

        let mut command = Command::new(&python);
        command.arg("-u");
        if backend == Backend::Deformer {
            command
                .arg(self.msst_dir.join(backend.script()))
                .arg("--model")
                .arg(self.model.cli_name())
                .arg("--models")
                .arg(&self.models_dir)
                .arg("--output")
                .arg(&staging)
                .args(&self.files);
        } else if backend == Backend::Uvr {
            command
                .arg(self.msst_dir.join(backend.script()))
                .arg("--model")
                .arg(self.model.cli_name())
                .arg("--models")
                .arg(&self.models_dir)
                .arg("--output")
                .arg(&staging)
                .arg("--overlap")
                .arg(self.overlap.to_string())
                .args(&self.files);
        } else {
            command
                .arg(self.msst_dir.join("run.py"))
                .arg(self.model.cli_name())
                .arg("--models")
                .arg(&self.models_dir)
                .arg("--output")
                .arg(&staging)
                .arg("--overlap")
                .arg(self.overlap.to_string());
            if self.tta {
                command.arg("--tta");
            }
            if self.fp32 {
                command.arg("--fp32");
            }
            if self.override_chunk {
                command
                    .arg("--chunk-seconds")
                    .arg(self.chunk_seconds.to_string());
            }
            command.args(&self.files);
        }
        // MSST draws one bar per file, three with TTA; DeFormer one per file. UVR bars vary
        // by architecture.
        let passes = match backend {
            Backend::Uvr => 0,
            Backend::Deformer => self.files.len(),
            Backend::Msst => self.files.len() * if self.tta { 3 } else { 1 } * self.model.parts().len(),
        };
        self.job = Job::Model;
        self.launch(command, passes, self.model.label());
    }

    fn python(&mut self) -> Option<PathBuf> {
        // Layout: <app>/backend + <app>/work (setup.ps1 makes work/msst-env); a backend
        // folder one level deeper finds work two levels up.
        let venv_python = if cfg!(windows) { "msst-env/Scripts/python.exe" } else { "msst-env/bin/python" };
        let candidates = ["../work", "../../work"].map(|work| self.msst_dir.join(work).join(venv_python));
        if let Some(python) = candidates.iter().find(|path| path.is_file()) {
            Some(python.clone())
        } else {
            self.status = format!("Не найден Python MSST: {}", candidates[0].display());
            None
        }
    }

    /// Combines the stems the finished `runs` have in common (`ensemble_run.py`).
    fn start_ensemble(&mut self, method: &str, runs: &[(Model, PathBuf)]) {
        if self.busy {
            return;
        }
        let script = self.msst_dir.join("ensemble_run.py");
        if !script.is_file() {
            self.status = "Не найден ensemble_run.py рядом с run.py.".into();
            return;
        }
        let Some(python) = self.python() else { return };
        let Some(staging) = self.staging_dir() else { return };
        let mut command = Command::new(&python);
        command
            .arg("-u")
            .arg(script)
            .arg("--method")
            .arg(method)
            .arg("--output")
            .arg(staging);
        for (model, folder) in runs {
            let mut run = std::ffi::OsString::from(format!("{}=", model.cli_name()));
            run.push(folder);
            command.arg("--run").arg(run);
        }
        command.args(&self.files);
        self.job = Job::Ensemble;
        self.launch(command, 0, "Ensemble");
    }

    /// Downloads the checkpoints of `models` that are missing (`fetch_models.py`).
    fn start_download(&mut self, models: &[Model]) {
        if self.busy {
            return;
        }
        let script = self.msst_dir.join("fetch_models.py");
        if !script.is_file() {
            self.status = "Не найден fetch_models.py рядом с run.py.".into();
            return;
        }
        let Some(python) = self.python() else { return };
        let mut command = Command::new(&python);
        command.arg("-u").arg(script).arg("--models").arg(&self.models_dir).arg("--only");
        command.args(models.iter().flat_map(|model| model.parts()).map(|part| part.model_files().0));
        self.job = Job::Download;
        self.launch(command, 0, "Download");
    }

    fn launch(&mut self, mut command: Command, passes: usize, label: &str) {
        // UTF-8 so Cyrillic file names cannot crash `print`; stdin closed so nothing
        // can wait for input from a window-less GUI process.
        command
            .current_dir(&self.msst_dir)
            .env("PYTHONIOENCODING", "utf-8")
            .env("PYTHONUNBUFFERED", "1")
            .env("TQDM_MININTERVAL", "0.5")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x08000000);
        }

        let child = match command.spawn() {
            Ok(child) => child,
            Err(error) => {
                self.status = format!("Не удалось запустить Python: {error}");
                return;
            }
        };
        let (tx, rx) = mpsc::channel();
        self.receiver = Some(rx);
        self.child = Some(child.id());
        self.cancelled = false;
        // The log covers the whole Split session, one section per job.
        if !self.log.is_empty() {
            self.log.push_back(String::new());
        }
        self.log.push_back(format!("── {label} ──"));
        self.result_dir = None;
        self.progress = -1.0;
        self.stage = "запуск Python…".into();
        self.passes_total = passes;
        self.passes_done = 0;
        self.bar = 0.0;
        self.bars_started = None;
        self.status.clear();
        self.busy = true;
        thread::spawn(move || run_worker(child, tx));
    }

    fn stop(&mut self) {
        if let Some(pid) = self.child {
            self.cancelled = true;
            self.stage = "останавливаю…".into();
            thread::spawn(move || kill_tree(pid));
        }
    }

    /// Turns a log line into a short stage description for the status line.
    fn note_stage(&mut self, line: &str) {
        let stage = if line.starts_with("GPU:") || line.starts_with("Start from checkpoint") {
            "загружаю модель…"
        } else if line.starts_with("Little free VRAM") {
            "мало свободной видеопамяти, может работать медленно…"
        } else if line.starts_with("Model load time") || line.starts_with("Loaded model on") {
            "обрабатываю…"
        } else if line.starts_with("Downloading ") {
            "скачиваю…"
        } else {
            return;
        };
        if !self.cancelled {
            self.stage = stage.into();
        }
    }

    fn poll_worker(&mut self) {
        let mut finished = None;
        let events: Vec<_> = match &self.receiver {
            Some(receiver) => receiver.try_iter().collect(),
            None => Vec::new(),
        };
        for event in events {
            match event {
                WorkerEvent::Log(line) => {
                    if let Some(path) = line.strip_prefix("Output: ") {
                        self.result_dir = Some(PathBuf::from(path.trim()));
                    }
                    if let Some(progress) = parse_progress(&line) {
                        self.show_progress(progress);
                    } else {
                        self.note_stage(&line);
                    }
                    self.log.push_back(line);
                    while self.log.len() > 2000 {
                        self.log.pop_front();
                    }
                }
                WorkerEvent::Progress(line) => {
                    if let Some(progress) = parse_progress(&line) {
                        self.show_progress(progress);
                    }
                }
                WorkerEvent::Finished(code) => finished = Some(code),
            }
        }
        if let Some(code) = finished {
            self.busy = false;
            self.child = None;
            self.receiver = None;
            self.progress = -1.0;
            self.stage.clear();
            self.status = if self.cancelled {
                "Остановлено.".into()
            } else {
                match code {
                    Some(0) if self.job == Job::Download => "Готово. Модели скачаны.".into(),
                    Some(0) => "Готово.".into(),
                    code => self.failure(code),
                }
            };
        }
    }

    fn show_progress(&mut self, progress: Progress) {
        if self.cancelled {
            return;
        }
        if progress.fraction + 0.01 < self.bar {
            self.passes_done += 1;
        }
        self.bar = progress.fraction;
        let started = *self.bars_started.get_or_insert_with(std::time::Instant::now);
        if self.passes_total == 0 {
            self.progress = progress.fraction;
            let percent = (progress.fraction * 100.0).floor();
            self.stage = match progress.remaining {
                Some(eta) if progress.fraction < 1.0 => format!("{percent} % · осталось {eta}"),
                _ => format!("{percent} %"),
            };
            return;
        }
        let total = self.passes_total as f32;
        let current = self.passes_done.min(self.passes_total - 1) as f32;
        let overall = ((current + progress.fraction) / total).clamp(0.0, 1.0);
        self.progress = overall;
        if overall >= 1.0 {
            self.stage = "сохраняю результат…".into();
            return;
        }
        let mut stage = String::new();
        if self.files.len() > 1 {
            let per_file = self.passes_total / self.files.len();
            let file = (self.passes_done / per_file + 1).min(self.files.len());
            stage += &format!("файл {file}/{} · ", self.files.len());
        }
        stage += &format!("{} %", (overall * 100.0).floor());
        let elapsed = started.elapsed().as_secs_f32();
        if overall >= 0.03 && elapsed >= 5.0 {
            let left = (elapsed / overall * (1.0 - overall)).round() as u64;
            stage += &format!(" · осталось {}:{:02}", left / 60, left % 60);
        }
        self.stage = stage;
    }

    /// The most telling line of a failed run: the exception at the end of the traceback.
    fn failure(&self, code: Option<i32>) -> String {
        if self.log.iter().any(|line| line.starts_with("GPU MEMORY FULL")) {
            return "Не хватило видеопамяти. Выгрузи модели из LM Studio или уменьши Chunk length."
                .into();
        }
        let reason = self.log.iter().rev().find_map(|line| {
            let line = line.strip_prefix("⚠ ")?;
            let (kind, message) = line.split_once(": ")?;
            let is_exception = !kind.contains(' ')
                && (kind.ends_with("Error") || kind.ends_with("Exception"));
            is_exception.then(|| format!("{kind}: {message}"))
        });
        match (reason, code) {
            (Some(reason), _) => format!("Ошибка: {reason}"),
            (None, Some(code)) => format!(
                "Обработка завершилась с ошибкой (код {code}). Подробности в Open last session."
            ),
            (None, None) => "Python-процесс завершился без кода возврата.".into(),
        }
    }
}

fn run_worker(mut child: std::process::Child, tx: Sender<WorkerEvent>) {
    let mut readers: Vec<JoinHandle<()>> = Vec::new();
    if let Some(stream) = child.stdout.take() {
        readers.push(spawn_reader(stream, false, tx.clone()));
    }
    if let Some(stream) = child.stderr.take() {
        readers.push(spawn_reader(stream, true, tx.clone()));
    }
    let code = child.wait().ok().and_then(|status| status.code());
    for reader in readers {
        let _ = reader.join();
    }
    let _ = tx.send(WorkerEvent::Finished(code));
}

/// Reads a pipe until it closes. Splits on both `\n` and `\r` so tqdm redraws arrive
/// as they happen, decodes lossily and never stops early: a reader that gives up
/// leaves the pipe full and blocks Python on its next write.
fn spawn_reader<R: Read + Send + 'static>(
    mut stream: R,
    is_error: bool,
    tx: Sender<WorkerEvent>,
) -> JoinHandle<()> {
    thread::spawn(move || {
        let emit = |line: &[u8], redraw: bool| {
            let text = clean_line(line);
            if text.is_empty() {
                return;
            }
            let event = if redraw {
                WorkerEvent::Progress(text)
            } else if is_error {
                WorkerEvent::Log(format!("⚠ {text}"))
            } else {
                WorkerEvent::Log(text)
            };
            let _ = tx.send(event);
        };
        let mut buffer = [0u8; 8192];
        let mut line = Vec::new();
        // Python on Windows ends lines with `\r\n`; a lone `\r` is a tqdm redraw.
        let mut after_cr = false;
        loop {
            let count = match stream.read(&mut buffer) {
                Ok(0) => break,
                Ok(count) => count,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            };
            for &byte in &buffer[..count] {
                if after_cr && byte != b'\n' {
                    emit(&line, true);
                    line.clear();
                }
                after_cr = false;
                match byte {
                    b'\n' => {
                        emit(&line, false);
                        line.clear();
                    }
                    b'\r' => after_cr = true,
                    _ => line.push(byte),
                }
            }
            // tqdm writes "\r<bar>" and terminates it only with the next redraw;
            // pass the bar on right away so the status is not one redraw behind.
            if !after_cr && line.windows(2).any(|pair| pair == b"%|") {
                let _ = tx.send(WorkerEvent::Progress(clean_line(&line)));
            }
        }
        emit(&line, false);
    })
}

/// Opens the file's folder with the file selected.
fn select_in_explorer(path: &Path) {
    if !path.exists() {
        return open_folder(path.parent().unwrap_or(path));
    }
    let mut command = Command::new("explorer.exe");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.raw_arg(format!("/select,\"{}\"", path.display()));
    }
    let _ = command.spawn();
}

fn open_folder(path: &Path) {
    if path.exists() {
        let _ = Command::new("explorer.exe").arg(path).spawn();
    }
}

fn find_msst_dir() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("MSST_ROOT").map(PathBuf::from) {
        if path.join("run.py").is_file() {
            return Some(path);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        // The exe sits next to `backend` (or in target/<profile> under the project).
        for ancestor in exe.ancestors() {
            for dir in [ancestor.join("backend"), ancestor.to_path_buf()] {
                if dir.join("run.py").is_file() {
                    return Some(dir);
                }
            }
        }
    }
    None
}

/// The first `VISIBLE_MODELS` entries are listed in the Model panel. The dedicated
/// instrumental model is not in the design; it is reached through the Instrumental task.
const MODELS: &[Model] = &[
    Model::LeapVocals,
    Model::Viperx,
    Model::SixStems,
    Model::UvrBve,
    Model::KaraokeAnvuew,
    Model::KaraokeBecruily,
    Model::MelBandKaraoke,
    Model::UvrKaraoke,
    Model::Dereverb,
    Model::DeformerS,
    Model::Instrumental,
    Model::DryVocal,
];
const VISIBLE_MODELS: usize = 10;

/// Ensemble choices: label and `ensemble_run.py --method`. Index 0 is Off.
const ENSEMBLE: &[(&str, &str)] = &[
    ("Off", ""),
    ("Average", "avg_wave"),
    ("Median", "median_wave"),
    ("Min spec", "min_fft"),
    ("Max spec", "max_fft"),
];

/// Chunk length choices in seconds; 0 keeps the model's own chunk size.
const CHUNKS: &[u8] = &[0, 4, 6, 8, 10, 12, 16];

const TASKS: &[(&str, bool, Option<Model>)] = &[
    ("Vocal", false, Some(Model::LeapVocals)),
    ("Back vocal", true, Some(Model::UvrBve)),
    ("Front vocal", true, Some(Model::KaraokeAnvuew)),
    ("Dry vocal", true, Some(Model::DryVocal)),
    ("Instrumental", false, Some(Model::Instrumental)),
    ("Drums", true, Some(Model::SixStems)),
    ("Bass", true, Some(Model::SixStems)),
    ("Strings & wind", true, Some(Model::DeformerS)),
    ("Synths", true, None),
];

struct Piston {
    app: App,
    task: Option<usize>,
    anchor: usize,
    selected: std::ops::RangeInclusive<usize>,
    pending: VecDeque<Model>,
    /// Models in the current Split run, for the "2/3" prefix in the status line.
    queue_total: usize,
    /// Jobs started in this Split session (models, then the ensemble step).
    step: usize,
    /// Index into ENSEMBLE; 0 is Off.
    ensemble: usize,
    ensemble_pending: bool,
    /// Missing checkpoints to download before the models run.
    download: Vec<Model>,
    /// Result folders of the models finished in this Split session.
    runs: Vec<(Model, PathBuf)>,
    /// Run folders to move into the results folder when the session ends
    /// (model runs, and `None` for the ensemble).
    finished: Vec<(Option<Model>, PathBuf)>,
    /// The first stem saved by the last session; Open last result selects it.
    last_result: Option<PathBuf>,
    /// The startup screen (folder choice) is showing.
    setup: bool,
}

impl Piston {
    fn start_next(&mut self) {
        let download = std::mem::take(&mut self.download);
        if !download.is_empty() {
            self.step += 1;
            self.app.start_download(&download);
            if !self.app.busy {
                self.pending.clear();
                self.ensemble_pending = false;
            }
        } else if let Some(model) = self.pending.pop_front() {
            self.step += 1;
            self.app.model = model;
            self.app.start();
            if !self.app.busy {
                self.pending.clear();
                self.ensemble_pending = false;
            }
        } else if std::mem::take(&mut self.ensemble_pending) && self.runs.len() >= 2 {
            self.step += 1;
            let (_, method) = ENSEMBLE[self.ensemble];
            self.app.start_ensemble(method, &self.runs.clone());
        }
    }

    /// Ensemble needs at least two selected models that share a stem.
    fn ensemble_available(&self) -> bool {
        let selected: Vec<Model> = self.selected.clone().map(|index| MODELS[index]).collect();
        selected.iter().enumerate().any(|(i, model)| {
            model.stems().iter().any(|stem| selected[i + 1..].iter().any(|other| other.stems().contains(stem)))
        })
    }

    /// Queues `models` (and the download of those missing) as a fresh run.
    fn queue(&mut self, models: Vec<Model>, download: Vec<Model>, ensemble: bool) {
        let missing: Vec<Model> =
            download.into_iter().filter(|model| model.missing_in(&self.app.models_dir)).collect();
        self.ensemble_pending = ensemble;
        self.queue_total = models.len() + usize::from(!missing.is_empty()) + usize::from(ensemble);
        self.pending = models.into();
        self.download = missing;
        self.step = 0;
        self.runs.clear();
        self.finished.clear();
        self.app.log.clear();
        self.start_next();
    }

    /// Moves the stems of the session's finished runs into the results folder as
    /// `<track>_<stem>.wav`. A stem that several models produced gets the model's tag
    /// (`_leap`, `_viperx`); the ensemble's combined stem keeps the plain name.
    fn finish_session(&mut self) {
        let finished = std::mem::take(&mut self.finished);
        if finished.is_empty() {
            return;
        }
        let models: Vec<Model> = finished.iter().filter_map(|(model, _)| *model).collect();
        let staging = self.app.results_dir.join(".piston");
        let mut saved = Vec::new();
        let mut failure = None;
        for (model, run) in &finished {
            let suffix = |stem: &str| match model {
                Some(model) if models.iter().filter(|other| other.stems().contains(&stem)).count() > 1 => {
                    format!("_{}", model.tag())
                }
                _ => String::new(),
            };
            match export_run(run, &self.app.files, &self.app.results_dir, &suffix) {
                Ok(mut paths) => {
                    saved.append(&mut paths);
                    // Only the backend's metadata is left in our own staging folder.
                    if run.starts_with(&staging) {
                        let _ = std::fs::remove_dir_all(run);
                    }
                }
                Err(error) => failure = Some(format!("{}: {error}", run.display())),
            }
        }
        for path in &saved {
            self.app.log.push_back(format!("Saved: {}", path.display()));
        }
        if !saved.is_empty() {
            self.last_result = saved.first().cloned();
        }
        if let Some(error) = failure {
            self.app.status = format!("Не удалось сохранить стемы: {error}");
        } else if self.app.status.starts_with("Готово") && !saved.is_empty() {
            self.app.status = format!("Готово. Стемы в {}", self.app.results_dir.display());
        }
    }

    /// "7 of 10 models are here…" for the startup screen.
    fn models_note(&self) -> String {
        let dir = &self.app.models_dir;
        let own: Vec<Model> = MODELS.iter().copied().filter(|model| model.parts() == [*model]).collect();
        let present = own.iter().filter(|model| !model.missing_in(dir)).count();
        let missing: u64 = own.iter().map(|model| model.bytes_missing(dir)).sum();
        if present == own.len() {
            format!("All {} models are here.", own.len())
        } else if present == 0 {
            format!("No models here yet. Download all on the next screen fetches them, {}.", format_size(missing))
        } else {
            format!(
                "{present} of {} models are here. Download all on the next screen fetches the rest, {}.",
                own.len(),
                format_size(missing)
            )
        }
    }

    fn save_folders(&mut self) {
        if let Err(error) = save_settings(&self.app.models_dir, &self.app.results_dir) {
            self.app.status = format!("Не удалось сохранить настройки: {error}");
        }
    }

    fn selected_models(&self) -> Vec<Model> {
        self.selected.clone().map(|index| MODELS[index]).collect()
    }

    fn overlap_values(&self) -> &'static [u8] {
        self.selected
            .clone()
            .map(|index| MODELS[index].overlap_values())
            .find(|values| !values.is_empty())
            .unwrap_or_default()
    }

    fn refresh(&self, ui: &PistonWindow) {
        let app = &self.app;
        ui.set_task_index(self.task.map_or(-1, |index| index as i32));
        ui.set_models(model_of(MODELS[..VISIBLE_MODELS].iter().enumerate().map(
            |(index, item)| ModelRow {
                name: item.label().into(),
                detail: item.description().into(),
                selected: self.selected.contains(&index),
                missing: if item.bytes_missing(&app.models_dir) > 0 {
                    format_size(item.download_size()).into()
                } else {
                    SharedString::new()
                },
            },
        )));
        // Chains only reuse other models' files; count every checkpoint once.
        let missing_all: u64 = MODELS
            .iter()
            .filter(|model| model.parts() == [**model])
            .map(|model| model.bytes_missing(&app.models_dir))
            .sum();
        let selected_missing: Vec<Model> =
            self.selected_models().into_iter().filter(|model| model.missing_in(&app.models_dir)).collect();
        let missing_selected: u64 =
            selected_missing.iter().map(|model| model.bytes_missing(&app.models_dir)).sum();
        ui.set_download_label(if missing_all > 0 {
            format!("Download all · {}", format_size(missing_all)).into()
        } else {
            SharedString::new()
        });
        ui.set_needs_download(!selected_missing.is_empty());
        ui.set_split_label(
            match (selected_missing.is_empty(), app.files.is_empty()) {
                (true, _) => "Split audio".to_string(),
                (false, true) if missing_selected > 0 => {
                    format!("Download models · {}", format_size(missing_selected))
                }
                (false, true) => "Download models".to_string(),
                (false, false) if missing_selected > 0 => {
                    format!("Download & split · {}", format_size(missing_selected))
                }
                (false, false) => "Download & split".to_string(),
            }
            .into(),
        );
        let supported = self.overlap_values();
        let overlaps: &[u8] = if supported.is_empty() { &[2, 4, 8] } else { supported };
        ui.set_overlaps(model_of(overlaps.iter().copied().map(i32::from)));
        ui.set_overlap_index(
            overlaps
                .iter()
                .position(|&value| value == app.overlap)
                .unwrap_or(overlaps.len() / 2) as i32,
        );
        ui.set_overlap_enabled(!supported.is_empty());
        ui.set_advanced(self.selected.clone().any(|index| MODELS[index].backend() == Backend::Msst));
        ui.set_busy(app.busy);
        ui.set_tta(app.tta);
        ui.set_fp32(app.fp32);
        ui.set_chunk_options(model_of(CHUNKS.iter().map(|&seconds| {
            SharedString::from(if seconds == 0 {
                "Auto".to_string()
            } else {
                format!("{seconds} s")
            })
        })));
        let chunk = if app.override_chunk { app.chunk_seconds } else { 0 };
        ui.set_chunk_index(CHUNKS.iter().position(|&value| value == chunk).unwrap_or(0) as i32);
        let status = if app.busy {
            let queue = if self.queue_total > 1 {
                format!("{}/{} · ", self.step, self.queue_total)
            } else {
                String::new()
            };
            let label = match app.job {
                Job::Model => app.model.label(),
                Job::Ensemble => "Ensemble",
                Job::Download => "Загрузка моделей",
            };
            format!("{queue}{label} · {}", app.stage)
        } else {
            app.status.clone()
        };
        ui.set_status(status.into());
        ui.set_progress(app.progress);
        ui.set_ensemble_options(model_of(ENSEMBLE.iter().map(|(label, _)| SharedString::from(*label))));
        ui.set_ensemble_index(self.ensemble as i32);
        ui.set_ensemble_enabled(self.ensemble_available());
        let names: Vec<String> = app
            .files
            .iter()
            .map(|path| path.file_name().unwrap_or_default().to_string_lossy().into_owned())
            .collect();
        ui.set_has_files(!names.is_empty());
        ui.set_file_label(
            match names.len() {
                0 => String::new(),
                1 => names[0].clone(),
                count => format!("{count} files · {}", names.join(", ")),
            }
            .into(),
        );
        // Windows separators, whatever the path was typed with ("E:/models").
        let shown = |path: &Path| SharedString::from(path.to_string_lossy().replace('/', "\\"));
        ui.set_msst_path(shown(&app.msst_dir));
        ui.set_models_path(shown(&app.models_dir));
        ui.set_results_path(shown(&app.results_dir));
        ui.set_show_setup(self.setup);
        if self.setup {
            ui.set_models_note(self.models_note().into());
        }
        ui.set_has_log(!app.log.is_empty());
        ui.set_has_result(self.last_result.is_some());
    }
}

fn model_of<T: Clone + 'static>(items: impl IntoIterator<Item = T>) -> ModelRc<T> {
    ModelRc::new(VecModel::from(items.into_iter().collect::<Vec<_>>()))
}

fn main() -> Result<(), slint::PlatformError> {
    slint::BackendSelector::new()
        .backend_name("winit".into())
        .renderer_name("skia".into())
        .select()?;
    let ui = PistonWindow::new()?;
    let state = Rc::new(RefCell::new(Piston {
        app: App::new(),
        task: Some(0),
        anchor: 0,
        selected: 0..=0,
        pending: VecDeque::new(),
        queue_total: 0,
        step: 0,
        ensemble: 0,
        ensemble_pending: false,
        download: Vec::new(),
        runs: Vec::new(),
        finished: Vec::new(),
        last_result: None,
        setup: load_settings().is_none(),
    }));
    ui.set_tasks(model_of(TASKS.iter().map(|(label, nested, model)| {
        TaskRow {
            name: (*label).into(),
            nested: *nested,
            available: model.is_some(),
        }
    })));
    state.borrow().refresh(&ui);

    macro_rules! bind {
        ($method:ident, |$state:ident $(, $arg:ident)*| $body:block) => {{
            let state = Rc::clone(&state);
            let weak = ui.as_weak();
            ui.$method(move |$($arg),*| {
                if let Some(ui) = weak.upgrade() {
                    let Ok(mut $state) = state.try_borrow_mut() else { return };
                    $body
                    $state.refresh(&ui);
                }
            });
        }};
    }

    bind!(on_pick_files, |state| {
        if let Some(files) = rfd::FileDialog::new()
            .add_filter("Audio", &["wav", "flac", "mp3", "m4a", "ogg", "aiff"])
            .pick_files()
        {
            state.app.add_files(files);
        }
    });
    bind!(on_clear_files, |state| {
        state.app.files.clear();
    });
    let shift = Rc::new(std::cell::Cell::new(false));
    let shift_for_click = Rc::clone(&shift);
    bind!(on_select_task, |state, index| {
        if let Some((_, _, Some(model))) = TASKS.get(index as usize) {
            if let Some(model_index) = MODELS.iter().position(|item| item == model) {
                state.task = Some(index as usize);
                state.anchor = model_index;
                state.selected = model_index..=model_index;
            }
        }
    });
    bind!(on_select_model, |state, index| {
        let index = index as usize;
        if index < VISIBLE_MODELS {
            if !(state.anchor < VISIBLE_MODELS) {
                state.anchor = index;
            }
            state.task = None;
            if !shift_for_click.get() {
                state.anchor = index;
            }
            state.selected = state.anchor.min(index)..=state.anchor.max(index);
        }
    });
    bind!(on_select_overlap, |state, index| {
        if let Some(&value) = state.overlap_values().get(index as usize) {
            state.app.overlap = value;
        }
    });
    bind!(on_reset_overlap, |state| {
        state.app.overlap = 4;
    });
    bind!(on_toggle_tta, |state| {
        state.app.tta = !state.app.tta;
    });
    bind!(on_set_precision, |state, fp32| {
        state.app.fp32 = fp32;
    });
    bind!(on_set_chunk, |state, index| {
        if let Some(&seconds) = CHUNKS.get(index as usize) {
            state.app.override_chunk = seconds != 0;
            if seconds != 0 {
                state.app.chunk_seconds = seconds;
            }
        }
    });
    // 0: MSST folder, 1: models, 2: results.
    bind!(on_pick_folder, |state, which| {
        let current = match which {
            1 => state.app.models_dir.clone(),
            2 => state.app.results_dir.clone(),
            _ => state.app.msst_dir.clone(),
        };
        let mut dialog = rfd::FileDialog::new();
        if let Some(start) = current.ancestors().find(|dir| dir.is_dir()) {
            dialog = dialog.set_directory(start);
        }
        if let Some(path) = dialog.pick_folder() {
            match which {
                1 => state.app.models_dir = path,
                2 => state.app.results_dir = path,
                _ => state.app.msst_dir = path,
            }
            // On the startup screen the choice is saved by Continue.
            if which != 0 && !state.setup {
                state.save_folders();
            }
        }
    });
    bind!(on_finish_setup, |state| {
        state.setup = false;
        state.save_folders();
    });
    let result_state = Rc::clone(&state);
    ui.on_open_result(move || {
        let state = result_state.borrow();
        if let Some(path) = &state.last_result {
            select_in_explorer(path);
        }
    });
    let log_state = Rc::clone(&state);
    ui.on_open_log(move || {
        let state = log_state.borrow();
        let path = std::env::temp_dir().join("piston-last-session.log");
        let text = state.app.log.iter().map(String::as_str).collect::<Vec<_>>().join("\r\n");
        if std::fs::write(&path, text).is_ok() {
            open_folder(&path);
        }
    });
    bind!(on_set_ensemble, |state, index| {
        if (index as usize) < ENSEMBLE.len() {
            state.ensemble = index as usize;
        }
    });
    bind!(on_download, |state| {
        if !state.app.busy {
            state.queue(Vec::new(), MODELS.to_vec(), false);
        }
    });
    bind!(on_stop, |state| {
        state.download.clear();
        state.pending.clear();
        state.ensemble_pending = false;
        state.app.stop();
    });
    bind!(on_split, |state| {
        if !state.app.busy {
            let models = state.selected_models();
            let ensemble = state.ensemble != 0 && state.ensemble_available();
            // Without audio the button only downloads the selected models.
            let runs = if state.app.files.is_empty() { Vec::new() } else { models.clone() };
            let ensemble = ensemble && !runs.is_empty();
            state.queue(runs, models, ensemble);
        }
    });

    let snapshot_state = Rc::clone(&state);
    let exit_state = Rc::clone(&state);
    let drag_state = Rc::clone(&state);
    let weak = ui.as_weak();
    ui.window().on_winit_window_event(move |_, event| {
        if let WindowEvent::ModifiersChanged(modifiers) = event {
            shift.set(modifiers.state().shift_key());
        } else if let WindowEvent::Focused(false) = event {
            shift.set(false);
        }
        if let WindowEvent::DroppedFile(path) = event {
            if let Some(ui) = weak.upgrade() {
                let Ok(mut state) = drag_state.try_borrow_mut() else {
                    return EventResult::Propagate;
                };
                if !state.app.busy {
                    state.app.add_files([path.clone()]);
                    state.refresh(&ui);
                }
            }
        }
        EventResult::Propagate
    });

    let _snapshot = snapshot::install(&ui, &snapshot_state);
    let _autorun = autorun::install(&ui, &snapshot_state);

    let timer = Timer::default();
    let weak = ui.as_weak();
    timer.start(TimerMode::Repeated, Duration::from_millis(100), move || {
        if let Some(ui) = weak.upgrade() {
            let Ok(mut state) = state.try_borrow_mut() else {
                return;
            };
            if state.app.busy {
                state.app.poll_worker();
                if !state.app.busy {
                    if state.app.status.starts_with("Готово") {
                        match (state.app.job, state.app.result_dir.clone()) {
                            (Job::Model, Some(folder)) => {
                                let model = state.app.model;
                                state.runs.push((model, folder.clone()));
                                state.finished.push((Some(model), folder));
                            }
                            (Job::Ensemble, Some(folder)) => state.finished.push((None, folder)),
                            _ => {}
                        }
                        state.start_next();
                    } else {
                        state.download.clear();
                        state.pending.clear();
                        state.ensemble_pending = false;
                        // A failed or stopped run leaves a partial folder in staging.
                        let staging = state.app.results_dir.join(".piston");
                        if let Some(run) = state.app.result_dir.take().filter(|run| run.starts_with(&staging)) {
                            let _ = std::fs::remove_dir_all(run);
                        }
                    }
                    // Done, stopped or failed: keep what finished.
                    if !state.app.busy {
                        state.finish_session();
                    }
                }
                state.refresh(&ui);
            }
        }
    });
    let result = ui.run();
    // Closing the window must not leave Python running on the GPU.
    if let Ok(state) = exit_state.try_borrow() {
        if let Some(pid) = state.app.child {
            kill_tree(pid);
        }
    }
    result
}

/// Backend debugging helper: `PISTON_AUTORUN=file.wav` adds the file, presses
/// Split with model `PISTON_AUTORUN_MODEL` (index in the Model list, default 0, or a
/// range `4-5`), ensemble `PISTON_AUTORUN_ENSEMBLE` (index in ENSEMBLE, default Off),
/// prints every status change to stderr and quits when the run ends.
/// `PISTON_AUTORUN_STOP=<seconds>` presses Stop after that many seconds;
/// `PISTON_AUTORUN=download` presses Download all.
mod autorun {
    use super::*;
    use std::time::Instant;

    pub fn install(ui: &PistonWindow, state: &Rc<RefCell<Piston>>) -> Option<Timer> {
        let file = PathBuf::from(std::env::var_os("PISTON_AUTORUN")?);
        // `PISTON_AUTORUN_MODEL=4-5` selects a range, like Shift-click.
        let models = std::env::var("PISTON_AUTORUN_MODEL").unwrap_or_default();
        let (first, last) = models.split_once('-').unwrap_or((&models, &models));
        let first: usize = first.parse().unwrap_or(0);
        let last: usize = last.parse().unwrap_or(first);
        let ensemble: usize =
            std::env::var("PISTON_AUTORUN_ENSEMBLE").ok().and_then(|value| value.parse().ok()).unwrap_or(0);
        let stop_after: Option<f32> =
            std::env::var("PISTON_AUTORUN_STOP").ok().and_then(|value| value.parse().ok());
        // `PISTON_AUTORUN=download` presses Download all instead of Split.
        let download = file.as_os_str() == "download";
        {
            let mut state = state.borrow_mut();
            state.setup = false;
            if !download {
                state.app.add_files([file]);
            }
            state.task = None;
            state.anchor = first;
            state.selected = first.min(VISIBLE_MODELS - 1)..=last.min(VISIBLE_MODELS - 1);
            state.ensemble = ensemble.min(ENSEMBLE.len() - 1);
        }
        // `PISTON_AUTORUN_TASK=<n>` picks a row of What to split instead of a model.
        if let Some(task) = std::env::var("PISTON_AUTORUN_TASK").ok().and_then(|value| value.parse::<i32>().ok()) {
            ui.invoke_select_task(task);
        }
        if download {
            ui.invoke_download();
        } else {
            ui.invoke_split();
        }
        let weak = ui.as_weak();
        let started = Instant::now();
        let mut last = String::new();
        let mut stopped = false;
        let timer = Timer::default();
        timer.start(TimerMode::Repeated, Duration::from_millis(200), move || {
            let Some(ui) = weak.upgrade() else { return };
            let elapsed = started.elapsed().as_secs_f32();
            let status = ui.get_status().to_string();
            if status != last {
                eprintln!("[{elapsed:7.1}] busy={} progress={:.2} {status}", ui.get_busy(), ui.get_progress());
                last = status;
            }
            if !stopped && stop_after.is_some_and(|limit| elapsed >= limit) && ui.get_busy() {
                stopped = true;
                eprintln!("[{elapsed:7.1}] pressing Stop");
                ui.invoke_stop();
            }
            if !ui.get_busy() {
                let _ = slint::quit_event_loop();
            }
        });
        Some(timer)
    }
}

/// Design-review helper: `PISTON_SNAPSHOT=out.bmp` renders the window once
/// (optionally at `PISTON_SNAPSHOT_SIZE=WxH` logical px) and exits.
/// `PISTON_SNAPSHOT_DEMO=1` fills in the sample track from the Figma mockup;
/// `PISTON_SNAPSHOT_OPEN=settings` opens the settings popup first, `=setup` shows
/// the startup screen.
mod snapshot {
    use super::*;

    pub fn install(ui: &PistonWindow, state: &Rc<RefCell<Piston>>) -> Option<Timer> {
        let out = PathBuf::from(std::env::var_os("PISTON_SNAPSHOT")?);
        let (w, h) = std::env::var("PISTON_SNAPSHOT_SIZE")
            .ok()
            .and_then(|s| {
                let (w, h) = s.split_once('x')?;
                Some((w.parse().ok()?, h.parse().ok()?))
            })
            .unwrap_or((693.0, 832.5));
        ui.window().set_size(slint::LogicalSize::new(w, h));
        // `PISTON_SNAPSHOT_OPEN=setup` shows the startup screen; otherwise the main one.
        {
            let mut state = state.borrow_mut();
            state.setup = std::env::var("PISTON_SNAPSHOT_OPEN").as_deref() == Ok("setup");
            state.refresh(ui);
        }
        if std::env::var_os("PISTON_SNAPSHOT_DEMO").is_some() {
            let mut state = state.borrow_mut();
            state
                .app
                .files
                .push(PathBuf::from("In Da [XA] ft Вунш Пунш - Гив ми мо.mp3"));
            state.refresh(ui);
        }
        // `PISTON_SNAPSHOT_SELECT=0-1` selects a model range; `_ENSEMBLE=1` picks a method.
        if let Ok(range) = std::env::var("PISTON_SNAPSHOT_SELECT") {
            let (first, last) = range.split_once('-').unwrap_or((&range, &range));
            let mut state = state.borrow_mut();
            let first: usize = first.parse().unwrap_or(0);
            state.task = None;
            state.selected = first..=last.parse().unwrap_or(first);
            state.ensemble = std::env::var("PISTON_SNAPSHOT_ENSEMBLE")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(0);
            state.refresh(ui);
        }
        // `PISTON_SNAPSHOT_PROGRESS=0.4` shows the running state at that progress.
        if let Some(progress) =
            std::env::var("PISTON_SNAPSHOT_PROGRESS").ok().and_then(|value| value.parse::<f32>().ok())
        {
            ui.set_busy(true);
            ui.set_progress(progress);
            ui.set_status(
                format!("Leap Xe · {} % · осталось 1:12", (progress * 100.0).floor()).into(),
            );
        }
        if std::env::var("PISTON_SNAPSHOT_OPEN").as_deref() == Ok("settings") {
            ui.invoke_show_settings();
        }
        let weak = ui.as_weak();
        let timer = Timer::default();
        timer.start(TimerMode::SingleShot, Duration::from_millis(1500), move || {
            if let Some(ui) = weak.upgrade() {
                match ui.window().take_snapshot() {
                    Ok(buffer) => {
                        if let Err(error) = write_bmp(&out, &buffer) {
                            eprintln!("snapshot write failed: {error}");
                        }
                    }
                    Err(error) => eprintln!("snapshot failed: {error}"),
                }
                let _ = slint::quit_event_loop();
            }
        });
        Some(timer)
    }

    fn write_bmp(
        path: &Path,
        buffer: &slint::SharedPixelBuffer<slint::Rgba8Pixel>,
    ) -> std::io::Result<()> {
        let (w, h) = (buffer.width(), buffer.height());
        let size = 54 + w * h * 4;
        let mut data = Vec::with_capacity(size as usize);
        data.extend_from_slice(b"BM");
        data.extend_from_slice(&size.to_le_bytes());
        data.extend_from_slice(&0u32.to_le_bytes());
        data.extend_from_slice(&54u32.to_le_bytes());
        data.extend_from_slice(&40u32.to_le_bytes());
        data.extend_from_slice(&(w as i32).to_le_bytes());
        data.extend_from_slice(&(-(h as i32)).to_le_bytes());
        data.extend_from_slice(&1u16.to_le_bytes());
        data.extend_from_slice(&32u16.to_le_bytes());
        data.extend_from_slice(&[0; 24]);
        for p in buffer.as_slice() {
            data.extend_from_slice(&[p.b, p.g, p.r, p.a]);
        }
        std::fs::write(path, data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tqdm_lines() {
        let line = "Processing audio chunks:  37%|███▋      | 326340/882000 [00:41<01:10,  7.9kit/s]";
        let progress = parse_progress(line).unwrap();
        assert!((progress.fraction - 0.37).abs() < 1e-6);
        assert_eq!(progress.remaining.as_deref(), Some("01:10"));
        let start = parse_progress("Processing audio chunks:   0%|          | 0/882000 [00:00<?, ?it/s]").unwrap();
        assert_eq!(start.fraction, 0.0);
        assert_eq!(start.remaining, None);
        assert!(parse_progress("BigShifts passes...:   0%|          | 0/1 [00:00<?, ?it/s]").is_none());
        assert!(parse_progress(" 45%|████▌     | 9/20 [00:12<00:14,  1.30s/it]").is_some());
        assert!(parse_progress("Model load time: 3.27 sec").is_none());
        // tqdm prints "100%" at 440778/441000; the exact counter says 99.95 %.
        let almost = parse_progress("Processing audio chunks: 100%|##########| 440778/441000 [02:06<00:00]").unwrap();
        assert!(almost.fraction < 1.0 && almost.fraction > 0.99);
        let over = parse_progress("Processing audio chunks: 100%|##########| 661167/441000 [03:09<00:00]").unwrap();
        assert_eq!(over.fraction, 1.0);
    }

    #[test]
    fn splits_crlf_lines_and_redraws() {
        let input: &[u8] = b"GPU: x\r\nbar 1%|\x1b[A\rbar 2%|\rbar 3%|\r\nnext\r\nlast";
        let (tx, rx) = mpsc::channel();
        spawn_reader(input, true, tx).join().unwrap();
        let events: Vec<String> = rx
            .try_iter()
            .map(|event| match event {
                WorkerEvent::Log(text) => format!("L:{text}"),
                WorkerEvent::Progress(text) => format!("P:{text}"),
                WorkerEvent::Finished(_) => "F".into(),
            })
            .collect();
        assert_eq!(
            events,
            ["L:⚠ GPU: x", "P:bar 1%|", "P:bar 2%|", "L:⚠ bar 3%|", "L:⚠ next", "L:⚠ last"]
        );
    }

    #[test]
    fn formats_download_sizes() {
        assert_eq!(format_size(126_782_699), "121 MB");
        assert_eq!(format_size(3_137_669_062), "2.9 GB");
    }

    #[test]
    fn exports_track_stem_names() {
        let root = std::env::temp_dir().join(format!("piston-export-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let run = root.join("run");
        let out = root.join("out");
        let track = run.join("001").join("Кубрик");
        std::fs::create_dir_all(&track).unwrap();
        for stem in ["vocals", "instrumental"] {
            std::fs::write(track.join(format!("{stem}.wav")), stem).unwrap();
        }
        std::fs::create_dir_all(&out).unwrap();
        std::fs::write(out.join("Кубрик.v2_vocals.wav"), "older").unwrap();
        let files = [Path::new("music").join("Кубрик.v2.mp3")];
        let tag = |stem: &str| if stem == "vocals" { String::new() } else { "_leap".to_string() };
        let saved = export_run(&run, &files, &out, &tag).unwrap();
        let names: Vec<String> =
            saved.iter().map(|path| path.file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(names, ["Кубрик.v2_instrumental_leap.wav", "Кубрик.v2_vocals (2).wav"]);
        assert_eq!(std::fs::read_to_string(out.join("Кубрик.v2_vocals.wav")).unwrap(), "older");
        assert!(!track.join("vocals.wav").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn reader_survives_invalid_utf8() {
        let input: &[u8] = b"\xff\xfe broken\r\nok\r\n";
        let (tx, rx) = mpsc::channel();
        spawn_reader(input, false, tx).join().unwrap();
        assert_eq!(rx.try_iter().count(), 2);
    }
}
