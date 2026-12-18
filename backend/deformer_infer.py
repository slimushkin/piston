"""Runs Meta's DeFormer (12 instrument-family stems) for Piston.

Writes <output>/<run>/<NNN>/<track>/<stem>.wav like the other backends. The DeFormer
source is unmodified in work/deformer-source (setup.ps1 fetches it); what it needs to
run on a 6 GB card is patched in here:

- The model body runs in bf16 autocast. GTX 16xx / RTX 20xx (compute capability 7.x)
  have no bf16 units and no memory-efficient attention kernel for bf16, and fp16
  overflows (NaN), so on those cards the body runs in fp32.
- One 4 s window asks for more than 11 GiB at once. Attention, MLP and the shared
  decoder treat their batch rows independently, so they run in slices: same numbers,
  a fraction of the memory.
- The attention kernel is limited to flash / memory-efficient: the fallback kernel
  builds the whole attention matrix and runs out of memory.
"""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import sys
import warnings

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
WORK = next((base / "work" for base in (HERE.parent, HERE.parent.parent)
             if (base / "work" / "deformer-source").is_dir()), HERE.parent / "work")
os.environ.setdefault("TORCH_HOME", str(WORK / "torch-cache"))
# Fewer fragmented blocks between the many sliced allocations.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(WORK / "deformer-source"))

MODELS = {"deformer-s": "deformer_s.pt"}
# DeFormer slot names -> the stem names Piston saves.
NAMES = {"ac_guitar": "acoustic_guitar", "e_guitar": "electric_guitar",
         "pitched_perc": "pitched_percussion", "sfx": "effects"}
# A stem this far below the mix is leakage, not an instrument in the track: not saved.
SILENT_DB = -50.0


def patch_for_small_gpus(torch, native_bf16, free_bytes):
    """Slicing (always) and an fp32 body (cards without bf16); see the module docstring."""
    from deformer.model import layers
    from deformer.model.blocks import PerSlotReadout
    from deformer.model.deformer import DeFormer

    # Elements of x per attention slice and positions per MLP slice. 6M / 4096 keep a
    # window under 4.2 GiB with 5 GiB free in fp32; bf16 activations are half the size.
    attn_elems = int(min(48e6, max(2e6, 1.2e6 * free_bytes / 2**30 * (2 if native_bf16 else 1))))
    mlp_rows = max(1024, attn_elems // 1500)
    attn, mlp, decode = layers.ResidualAttention.forward, layers.ResidualMLP.forward, DeFormer._decode

    def sliced_attn(self, x):
        per = max(1, attn_elems // (x.shape[1] * x.shape[2]))
        if x.shape[0] <= per:
            return attn(self, x)
        return torch.cat([attn(self, part) for part in x.split(per)], 0)

    def sliced_mlp(self, x):
        flat = x.reshape(-1, x.shape[-1])
        if flat.shape[0] <= mlp_rows:
            return mlp(self, x)
        return torch.cat([mlp(self, part) for part in flat.split(mlp_rows)], 0).view(x.shape)

    def sliced_decode(self, x, levels, rows_per_item, summed_readout=False):
        # One slot at a time; only the last stage (PerSlotReadout) has per-slot weights.
        if summed_readout or rows_per_item == 1:
            return decode(self, x, levels, rows_per_item, summed_readout)
        xs = x.view(-1, rows_per_item, *x.shape[1:])
        outs = []
        for k in range(rows_per_item):
            h = xs[:, k]
            for fusion, upsample, (skip, sizes, sizes_in) in zip(self.fusions, self.upsamplers, reversed(levels)):
                h = fusion(h, skip)
                h = upsample.slots[k](h, sizes, sizes_in) if isinstance(upsample, PerSlotReadout) \
                    else upsample(h, sizes, sizes_in)
            outs.append(h)
        return torch.stack(outs, dim=1).flatten(0, 1)

    layers.ResidualAttention.forward, layers.ResidualMLP.forward = sliced_attn, sliced_mlp
    DeFormer._decode = sliced_decode
    if not native_bf16:
        DeFormer._body_autocast = lambda self, x: torch.autocast(x.device.type, enabled=False)


def read(path, rate):
    """[channels, samples] float32 and its sample rate; librosa for what libsndfile cannot open."""
    import numpy as np
    import soundfile as sf
    import torch
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(np.ascontiguousarray(data.T)), sr
    except (sf.LibsndfileError, RuntimeError):
        import librosa
        data, sr = librosa.load(str(path), sr=rate, mono=False)
        return torch.from_numpy(np.atleast_2d(data).astype("float32")), sr


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=MODELS, default="deformer-s")
    parser.add_argument("--models", type=Path, default=HERE.parent / "models")
    parser.add_argument("--output", type=Path, default=HERE / "results", help="folder for the run folder")
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()
    files = [Path(item).resolve(strict=True) for item in args.files]
    checkpoint = (args.models / MODELS[args.model]).resolve(strict=True)
    if not (WORK / "deformer-source" / "deformer").is_dir():
        raise RuntimeError("DeFormer source is missing in work\\deformer-source. Run setup.cmd again.")

    import soundfile as sf
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from tqdm import tqdm
    warnings.filterwarnings("ignore", category=UserWarning)
    from deformer import Separator, load_model

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the NVIDIA driver and this Python environment.")
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    free, total = torch.cuda.mem_get_info()
    native_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    print(f"GPU: {torch.cuda.get_device_name(0)}; free {free/2**30:.2f} / {total/2**30:.2f} GiB; "
          f"{'bf16' if native_bf16 else 'fp32'}", flush=True)
    if free < 4 * 2**30:
        print("Little free VRAM: unload LM Studio models before a long run.", flush=True)
    patch_for_small_gpus(torch, native_bf16, free)
    model = load_model(checkpoint, device="cuda")
    print(f"Loaded model on cuda: {checkpoint.name}", flush=True)
    separator = Separator(model, overlap=0.5, batch_size=1)

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    result = args.output / f"{stamp}-{args.model}"
    result.mkdir(parents=True)
    (result / "run.json").write_text(json.dumps(
        {"model": args.model, "checkpoint": str(checkpoint), "files": [str(f) for f in files],
         "torch": torch.__version__, "device": torch.cuda.get_device_name(0),
         "body": "bf16" if native_bf16 else "fp32"}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Output: {result}", flush=True)

    rate = model.cfg.sample_rate
    window_starts, forward = separator._window_starts, model.forward
    written = 0
    for index, path in enumerate(files, 1):
        print(f"File {index}/{len(files)}: {path.name}", flush=True)
        wav, sr = read(path, rate)
        with tqdm(desc="Windows", unit="win", mininterval=0.5) as bar:
            def counted_starts(n, bar=bar):
                starts = window_starts(n)
                bar.reset(total=len(starts))
                return starts

            def counted_forward(chunks, bar=bar):
                out = forward(chunks)
                bar.update(1)
                return out

            separator._window_starts, model.forward = counted_starts, counted_forward
            try:
                with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                    stems = separator.separate(wav, sr)
            except torch.cuda.OutOfMemoryError:
                print("GPU MEMORY FULL. Unload LM Studio models and other GPU apps, then retry.", flush=True)
                raise
        folder = result / f"{index:03d}" / path.stem
        folder.mkdir(parents=True)
        mix_rms = max(wav.pow(2).mean().sqrt().item(), 1e-9)
        skipped = []
        for name, stem in stems.items():
            if not torch.isfinite(stem).all():
                raise RuntimeError(f"Invalid output for {name}: the model returned NaN.")
            level = 20 * math.log10(max(stem.pow(2).mean().sqrt().item(), 1e-12) / mix_rms)
            piston_name = NAMES.get(name, name)
            if level < SILENT_DB:
                skipped.append(piston_name)
                continue
            sf.write(folder / f"{piston_name}.wav", stem.numpy().T, sr, subtype="FLOAT")
            written += 1
        if skipped:
            print(f"Not in this track (silent, not saved): {', '.join(skipped)}", flush=True)
    print(f"DONE: {written} WAV FLOAT files.\n{result}", flush=True)


if __name__ == "__main__":
    main()
