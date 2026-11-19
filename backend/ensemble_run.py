"""Combines matching stems from several finished Piston runs with the MSST ensemble algorithms."""
import argparse
import datetime
import json
from pathlib import Path
import sys

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
# Piston layout: <app>/backend/*.py next to <app>/work; an older layout has
# <root>/outputs/MSST/*.py and <root>/work.
WORK = next((base / "work" for base in (HERE.parent, HERE.parent.parent)
             if (base / "work" / "msst-source").is_dir()), HERE.parent / "work")
sys.path.insert(0, str(WORK / "msst-source"))

METHODS = ("avg_wave", "median_wave", "min_fft", "max_fft", "avg_fft", "median_fft", "min_wave", "max_wave")


def stems_of(run_dir):
    """Maps (input index, stem name) to the WAV a run produced.

    Every backend writes <NNN>/<track>/<stem>.wav with the stem names Piston shows,
    so only like stems are combined."""
    found = {}
    for path in run_dir.glob("*/*/*.wav"):
        index = path.parent.parent.name
        if index.isdigit():
            found[(int(index), path.stem)] = path
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, default="avg_wave")
    parser.add_argument("--output", type=Path, required=True, help="results folder")
    parser.add_argument("--run", action="append", required=True, metavar="MODEL=DIR")
    parser.add_argument("files", nargs="+", help="the original inputs, in run order")
    args = parser.parse_args()

    runs = []
    for item in args.run:
        model, _, folder = item.partition("=")
        if not folder or not Path(folder).is_dir():
            raise ValueError(f"Missing run folder: {item}")
        runs.append((model, Path(folder)))

    groups = {}
    for model, folder in runs:
        for key, path in stems_of(folder).items():
            groups.setdefault(key, []).append((model, path))
    groups = {key: members for key, members in groups.items() if len(members) >= 2}
    if not groups:
        raise RuntimeError("The selected models have no stems in common to combine.")

    import numpy as np
    import soundfile as sf
    from tqdm import tqdm
    from ensemble import average_waveforms

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    result = args.output / f"{stamp}-ensemble-{args.method}"
    result.mkdir(parents=True)
    print(f"Ensemble: {args.method}; {len(groups)} stems from {len(runs)} runs", flush=True)
    print(f"Output: {result}", flush=True)

    written = []
    for (index, stem), members in tqdm(sorted(groups.items()), desc="Ensemble"):
        waves, rate = [], None
        for model, path in members:
            data, sr = sf.read(path, dtype="float32", always_2d=True)
            if rate is not None and sr != rate:
                raise RuntimeError(f"Sample rates differ for {stem}: {rate} and {sr} ({path})")
            rate = sr
            if data.shape[1] == 1:
                data = np.repeat(data, 2, axis=1)
            waves.append(data.T)
        # Backends pad differently; the stems are aligned at the start.
        length = min(wave.shape[-1] for wave in waves)
        stack = np.stack([wave[:2, :length] for wave in waves])
        mixed = average_waveforms(stack, np.ones(len(waves)), args.method)
        if not np.isfinite(mixed).all():
            raise RuntimeError(f"Invalid ensemble output for {stem}.")
        track = Path(args.files[index - 1]).stem if index <= len(args.files) else f"{index:03d}"
        target = result / f"{index:03d}" / track / f"{stem}.wav"
        target.parent.mkdir(parents=True, exist_ok=True)
        sf.write(target, mixed.T, rate, subtype="FLOAT")
        written.append({"file": str(target.relative_to(result)), "stem": stem, "frames": int(length),
                        "sources": [{"model": model, "file": str(path)} for model, path in members]})

    (result / "ensemble.json").write_text(
        json.dumps({"method": args.method, "runs": [{"model": m, "folder": str(f)} for m, f in runs],
                    "stems": written}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"DONE: {len(written)} WAV FLOAT files.\n{result}", flush=True)


if __name__ == "__main__":
    main()
