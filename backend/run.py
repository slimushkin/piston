"""Small file launcher for the unmodified ZFTurbo MSST inference engine."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import sys

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
# Piston layout: <app>/backend/*.py next to <app>/work; an older layout has
# <root>/outputs/MSST/*.py and <root>/work.
WORK = next((base / "work" for base in (HERE.parent, HERE.parent.parent)
             if (base / "work" / "msst-source").is_dir()), HERE.parent / "work")
os.environ.setdefault("MPLCONFIGDIR", str(WORK / "mpl-cache"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(WORK / "numba-cache"))
os.environ.setdefault("TORCH_HOME", str(WORK / "torch-cache"))
sys.path.insert(0, str(WORK / "msst-source"))

MODELS = {
    "vocals": ("bs_leap_xe_voc.ckpt", "leap_xe_config_voc.yaml"),
    "viperx": ("model_bs_roformer_ep_317_sdr_12.9755.ckpt", "model_bs_roformer_ep_317_sdr_12.9755.yaml"),
    "stems": ("BS-Rofo-SW-Fixed.ckpt", "BS-Rofo-SW-Fixed.yaml"),
    "instrumental": ("bs_leap_xe_inst.ckpt", "leap_xe_config_inst.yaml"),
    # Lead vocal; the karaoke mix (instrumental + backing vocals) is the remainder.
    # Runs here because audio-separator returns silence for this checkpoint.
    "roformer-karaoke": ("mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
                         "config_mel_band_roformer_karaoke.yaml"),
    "karaoke-anvuew": ("karaoke_bs_roformer_anvuew.ckpt", "karaoke_bs_roformer_anvuew.yaml"),
    "karaoke-becruily": ("bs_roformer_karaoke_frazer_becruily.ckpt", "config_karaoke_frazer_becruily.yaml"),
    "dereverb": ("dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt", "dereverb_bs_roformer_anvuew.yaml"),
}
MODEL_TYPES = {"roformer-karaoke": "mel_band_roformer"}
# Modes whose remainder (mix minus the target stem) is saved as instrumental.wav.
WITH_REMAINDER = ("vocals", "viperx", "roformer-karaoke", "karaoke-anvuew", "karaoke-becruily", "dereverb")
# Output names that say what the stem is ("instrumental" of a karaoke model keeps the backing vocals).
KARAOKE_NAMES = {"Vocals": "lead_vocal", "instrumental": "karaoke"}
RENAME = {"roformer-karaoke": KARAOKE_NAMES, "karaoke-anvuew": KARAOKE_NAMES, "karaoke-becruily": KARAOKE_NAMES,
          "dereverb": {"noreverb": "dry", "instrumental": "reverb"},
          "instrumental": {"other": "instrumental"}}
# Chains: each stage runs on the given stem of the previous stage ("" = the original input).
CHAINS = {"dry-vocal": (("vocals", ""), ("dereverb", "vocals"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=[*MODELS, *CHAINS])
    parser.add_argument("files", nargs="*")
    parser.add_argument("--models", type=Path, default=HERE.parent / "models")
    parser.add_argument("--overlap", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--chunk-seconds", type=float)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--output", type=Path, default=HERE / "results", help="folder for the run folder")
    parser.add_argument("--preview-seconds", type=float, default=0)
    parser.add_argument("--offset", type=float, default=30)
    args = parser.parse_args()

    if not args.files:
        from tkinter import Tk, filedialog
        window = Tk()
        window.withdraw()
        args.files = list(filedialog.askopenfilenames(
            title="Choose audio files for local separation",
            filetypes=[("Audio", "*.wav *.flac *.mp3 *.m4a *.ogg *.aiff"), ("All", "*.*")],
        ))
        window.destroy()
    if not args.files:
        return
    files = [Path(item).resolve(strict=True) for item in args.files]
    if any(not item.is_file() for item in files):
        raise ValueError("Choose audio files, not folders.")

    import numpy as np
    import soundfile as sf
    import torch
    import yaml
    from inference import proc_folder

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the NVIDIA driver and this Python environment.")
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    free, total = torch.cuda.mem_get_info()
    print(f"GPU: {torch.cuda.get_device_name(0)}; free {free/2**30:.2f} / {total/2**30:.2f} GiB", flush=True)
    if free < 4 * 2**30:
        print("Little free VRAM: unload LM Studio models before a long run.", flush=True)

    stages = CHAINS.get(args.mode, ((args.mode, ""),))
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    tag = f"{stamp}-{args.mode}" + ("-PREVIEW" if args.preview_seconds else "")
    job = WORK / "jobs" / tag
    inputs = job / "input"
    inputs.mkdir(parents=True)
    result = args.output / tag
    result.mkdir(parents=True)

    def prepare(mode):
        """Checkpoint and inference config for one model, with the GUI's settings applied."""
        ckpt_name, yaml_name = MODELS[mode]
        checkpoint = (args.models / ckpt_name).resolve(strict=True)
        config = yaml.load((args.models / yaml_name).read_text(encoding="utf-8"), Loader=yaml.FullLoader)
        config.setdefault("inference", {}).update(batch_size=1, num_overlap=args.overlap, normalize=False)
        if args.chunk_seconds:
            if args.chunk_seconds < 2:
                raise ValueError("Chunk duration must be at least 2 seconds.")
            config["inference"]["chunk_size"] = round(args.chunk_seconds * config["audio"]["sample_rate"])
        if args.fp32:
            config["training"]["use_amp"] = False
        seconds = config["inference"].get("chunk_size", config["audio"]["chunk_size"]) / config["audio"]["sample_rate"]
        config_path = job / f"config-{mode}.yaml"
        config_path.write_text(yaml.dump(config, sort_keys=False), encoding="utf-8")
        shutil.copy2(config_path, result / config_path.name)
        return checkpoint, config_path, seconds

    prepared = [prepare(mode) for mode, _ in stages]
    metadata = vars(args).copy()
    metadata.update(models=str(args.models), output=str(args.output), checkpoints=[str(item[0]) for item in prepared],
                    torch=torch.__version__, device=torch.cuda.get_device_name(0),
                    chunk_seconds=[item[2] for item in prepared],
                    source_commit=(WORK / "source-commit.txt").read_text().strip())
    (result / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    seconds = prepared[0][2]
    print(f"Mode: {args.mode}; chunk {seconds:.2f}s; overlap {args.overlap}; TTA {args.tta}", flush=True)
    print(f"Output: {result}", flush=True)
    expected_frames = {}
    for index, path in enumerate(files, 1):
        subfolder = inputs / f"{index:03d}"
        subfolder.mkdir()
        if args.preview_seconds:
            import librosa
            data, sr = librosa.load(str(path), sr=44100, mono=False,
                                   offset=args.offset, duration=args.preview_seconds)
            if data.size == 0:
                raise ValueError("Preview starts beyond the end of the audio.")
            staged = subfolder / f"{path.stem}_PREVIEW.wav"
            sf.write(staged, data.T, sr, subtype="FLOAT")
            expected_frames[f"{index:03d}"] = data.shape[-1]
        else:
            shutil.copy2(path, subfolder / path.name)

    for number, ((mode, source), (checkpoint, config_path, _)) in enumerate(zip(stages, prepared)):
        folder = inputs
        if source:
            # Feed the previous stage's stem, keeping the <NNN>/<track> layout.
            folder = job / f"input-{number}"
            for stem in result.glob(f"*/*/{source}.wav"):
                target = folder / stem.parent.parent.name / f"{stem.parent.name}.wav"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(stem, target)
        store = result if number == 0 else job / f"output-{number}"
        if len(stages) > 1:
            print(f"Stage {number + 1}/{len(stages)}: {mode}", flush=True)
        try:
            proc_folder({"model_type": MODEL_TYPES.get(mode, "bs_roformer"), "config_path": str(config_path),
                         "start_check_point": str(checkpoint), "input_folder": str(folder),
                         "store_dir": str(store), "device_ids": [0], "pcm_type": "FLOAT",
                         "extract_instrumental": mode in WITH_REMAINDER, "use_tta": args.tta,
                         "filename_template": "{dir_name}/{file_name}/{instr}"})
        except torch.cuda.OutOfMemoryError:
            print("GPU MEMORY FULL. Unload LM Studio models, then retry. A shorter chunk can also help.", flush=True)
            raise
        for wav in list(store.glob("*/*/*.wav")):
            name = RENAME.get(mode, {}).get(wav.stem, wav.stem)
            target = result / wav.parent.parent.name / wav.parent.name / f"{name}.wav"
            if wav != target:
                target.parent.mkdir(parents=True, exist_ok=True)
                wav.replace(target)

    outputs = list(result.rglob("*.wav"))
    per_stage = [6 if mode == "stems" else 2 if mode in WITH_REMAINDER else 1 for mode, _ in stages]
    expected_count = len(files) * sum(per_stage)
    if len(outputs) != expected_count:
        raise RuntimeError(f"Expected {expected_count} stems; found {len(outputs)}. Check unreadable inputs above.")
    validation = []
    for path in outputs:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        peak = float(np.abs(data).max())
        if not np.isfinite(data).all():
            raise RuntimeError(f"Invalid output: {path}. Retry with --fp32.")
        key = path.relative_to(result).parts[0]
        if key in expected_frames and len(data) != expected_frames[key]:
            raise RuntimeError(f"Unexpected output duration: {path}")
        validation.append({"file": str(path.relative_to(result)), "frames": len(data),
                           "sample_rate": sr, "channels": data.shape[1], "peak": peak})
    if all(item["peak"] == 0 for item in validation):
        print("All output stems are silent. If the input contains audio, retry with --fp32.", flush=True)
    (result / "validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    resolved_inputs = inputs.resolve()
    resolved_jobs = (WORK / "jobs").resolve()
    if resolved_inputs.is_relative_to(resolved_jobs) and resolved_inputs.name == "input":
        shutil.rmtree(resolved_inputs)  # Only verified, staged copies from this run.
    print(f"DONE: {len(outputs)} WAV FLOAT files.\n{result}", flush=True)


if __name__ == "__main__":
    main()
