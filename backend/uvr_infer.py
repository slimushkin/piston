"""Local UVR-compatible model runner used by the Rust desktop UI."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path


MODELS = {
    "bve": "UVR-BVE-4B_SN-44100-1.pth",
    "karaoke": "6_HP-Karaoke-UVR.pth",
    "roformer-karaoke": "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
}
# What the separator's Vocals / Instrumental outputs are, in the stem names Piston uses.
STEMS = {
    "bve": {"vocals": "backing_vocals", "instrumental": "without_backing_vocals"},
    "karaoke": {"vocals": "lead_vocal", "instrumental": "karaoke"},
    "roformer-karaoke": {"vocals": "lead_vocal", "instrumental": "karaoke"},
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overlap", type=int, default=4)
    parser.add_argument("--load-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()

    model_file = MODELS[args.model]
    model_path = args.models / model_file
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing model file: {model_path}")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    output_dir = args.output / f"uvr-{args.model}-{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output: {output_dir}", flush=True)

    # This only supplies metadata absent from current UVR's online hash registry.
    # The model weights and architecture implementation remain those of UVR.
    from audio_separator.separator import Separator

    sep = Separator(
        log_level=logging.INFO,
        model_file_dir=str(args.models),
        output_dir=str(output_dir),
        output_format="WAV",
        normalization_threshold=0.9,
        sample_rate=44100,
        use_soundfile=True,
        # FP16 autocast makes the VR models return pure silence on the GTX 1660 SUPER.
        use_autocast=False,
        vr_params={
            "batch_size": 1,
            "window_size": 512,
            "aggression": 5,
            "enable_tta": False,
            "enable_post_process": False,
            "high_end_process": False,
        },
        mdxc_params={"segment_size": 256, "batch_size": 1, "overlap": args.overlap},
    )

    if args.model in ("bve", "karaoke"):
        friendly_name = "UVR BVE 4B" if args.model == "bve" else "UVR 6 HP Karaoke"
        primary = "Vocals" if args.model == "bve" else "Instrumental"
        metadata = {
            "vr_model_param": "4band_v3",
            "primary_stem": primary,
            "is_karaoke": args.model == "karaoke",
            "is_bv_model": args.model == "bve",
            "is_bv_model_rebalanced": 0.9 if args.model == "bve" else 0.0,
        }

        def local_model_files(filename: str):
            if filename != model_file:
                raise ValueError(f"Unexpected local model: {filename}")
            return filename, "VR", friendly_name, str(model_path), None

        sep.download_model_files = local_model_files
        sep.load_model_data_using_hash = lambda _path: metadata
    else:
        config_name = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956_config.yaml"
        config_path = args.models / config_name
        # Earlier downloads used the model's generic UVR config filename.
        if not config_path.is_file():
            fallback = args.models / "config_mel_band_roformer_karaoke.yaml"
            if not fallback.is_file():
                raise FileNotFoundError(f"Missing RoFormer YAML config: {config_path}")
            config_path = fallback

        def local_model_files(filename: str):
            if filename != model_file:
                raise ValueError(f"Unexpected local model: {filename}")
            return filename, "MDXC", "MelBand RoFormer Karaoke (Aufr33 Viperx)", str(model_path), str(config_path)

        sep.download_model_files = local_model_files

    sep.load_model(model_file)
    print(f"Loaded model on {sep.torch_device}: {model_file}", flush=True)
    if args.load_only:
        return 0
    for index, source in enumerate(args.files, start=1):
        if not source.is_file():
            print(f"Skip missing input: {source}", file=sys.stderr, flush=True)
            continue
        prefix = f"{index:03d}"
        sep.separate(
            str(source),
            custom_output_names={"Vocals": f"{prefix}_vocals", "Instrumental": f"{prefix}_instrumental"},
        )
        # Same layout as the MSST runs: <NNN>/<track>/<stem>.wav.
        folder = output_dir / prefix / source.stem
        folder.mkdir(parents=True, exist_ok=True)
        for kind, stem in STEMS[args.model].items():
            produced = output_dir / f"{prefix}_{kind}.wav"
            if not produced.is_file():
                raise FileNotFoundError(f"The separator did not write {produced.name}")
            produced.replace(folder / f"{stem}.wav")
        print(f"Finished: {source.name}", flush=True)

    print(f"UVR complete: {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"UVR error: {exc}", file=sys.stderr, flush=True)
        raise
