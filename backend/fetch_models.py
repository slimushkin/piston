"""Downloads the model weights Piston needs into the models folder.

Skips files that are already there with the right size, resumes interrupted
downloads (<file>.part), checks SHA-256 and only then renames the file into place.
The YAML configs ship with Piston (configs/ next to this script) and are copied.
"""
import argparse
import hashlib
from pathlib import Path
import shutil
import ssl
import sys
import time
import urllib.error
import urllib.request

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
TRVLVR = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models"
LEAP = "https://huggingface.co/pcunwa/BS-Roformer-Leap/resolve/main/Xe"

# File, URL, size in bytes, SHA-256. Sizes are repeated in src/main.rs (Model::download_size).
WEIGHTS = [
    ("bs_leap_xe_voc.ckpt", f"{LEAP}/bs_leap_xe_voc.ckpt", 267796851,
     "b739c1d2d87a81cd3dd3844ed9ad0bd678708c7a0a761a03a1aaff9af79a096d"),
    ("model_bs_roformer_ep_317_sdr_12.9755.ckpt", f"{TRVLVR}/model_bs_roformer_ep_317_sdr_12.9755.ckpt",
     639331213, "5b84f37e8d444c8cb30c79d77f613a41c05868ff9c9ac6c7049c00aefae115aa"),
    ("BS-Rofo-SW-Fixed.ckpt",
     "https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.ckpt",
     699412152, "24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e"),
    ("UVR-BVE-4B_SN-44100-1.pth", f"{TRVLVR}/UVR-BVE-4B_SN-44100-1.pth", 223650277,
     "56165bdfa0dd5df7930ff76652200dc287e1bfef622bba5c812c736dc22067fe"),
    ("6_HP-Karaoke-UVR.pth", f"{TRVLVR}/6_HP-Karaoke-UVR.pth", 126782699,
     "4ce7eaaa9e56f09366b788aebf6d3a72aec8145692c56f1e090e4e7e2d7ce65f"),
    ("mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
     f"{TRVLVR}/mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt", 913096801,
     "1de20d459332fe8869aeb01327a31df0032262706e1365114e852dc271779813"),
    ("bs_leap_xe_inst.ckpt", f"{LEAP}/bs_leap_xe_inst.ckpt", 267798769,
     "33ee9415f491d257fa7a79f6e92a80d647bc71ed622bfef9a137b6e4250307d3"),
    ("karaoke_bs_roformer_anvuew.ckpt",
     "https://huggingface.co/anvuew/karaoke_bs_roformer/resolve/main/karaoke_bs_roformer_anvuew.ckpt",
     204486925, "206d04757cb5f75ca3b55f8a0a48f5c26aa2351d4ff3c7adbfc9affa30ea3ae4"),
    ("bs_roformer_karaoke_frazer_becruily.ckpt",
     "https://huggingface.co/becruily/bs-roformer-karaoke/resolve/main/bs_roformer_karaoke_frazer_becruily.ckpt",
     204436907, "eb90ee24c1154d83fbcfd27e96182f19e061557cc6e4746953125e08c29389f9"),
    ("dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt",
     "https://huggingface.co/anvuew/dereverb_bs_roformer/resolve/main/dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt",
     204496717, "b4dfa4c4aa251c0afc303e5d512d904a1c2255e51d8d0dbfbddb18d740563d42"),
    # Meta's DeFormer-S, CC-BY-NC 4.0 (non-commercial use only).
    ("deformer_s.pt", "https://huggingface.co/facebook/DeFormer/resolve/main/deformer_s.pt", 184163829,
     "b29e871046261030f0d8a589d7d5f6db57b5779897cd9c0c4ede0c9f18dd2718"),
]
CHUNK = 1 << 20
try:
    # Python's OpenSSL does not fetch missing intermediate certificates the way
    # Windows does, so GitHub's release CDN fails verification without this bundle.
    import certifi
    TLS = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    TLS = ssl.create_default_context()
ATTEMPTS = 5


def present(path, size):
    return path.is_file() and path.stat().st_size == size


def fetch(name, url, size, sha256, folder, bar):
    """Downloads one file into <name>.part, resuming and retrying, then verifies it."""
    part = folder / f"{name}.part"
    digest = hashlib.sha256()
    done = 0
    if part.is_file() and part.stat().st_size <= size:
        with part.open("rb") as existing:
            while block := existing.read(CHUNK):
                digest.update(block)
                done += len(block)
        bar.update(done)
    elif part.exists():
        part.unlink()
    for attempt in range(1, ATTEMPTS + 1):
        if done >= size:
            break
        request = urllib.request.Request(url, headers={"User-Agent": "Piston"})
        if done:
            request.add_header("Range", f"bytes={done}-")
        try:
            with urllib.request.urlopen(request, timeout=30, context=TLS) as response:
                if done and response.status != 206:  # The server ignored Range: start over.
                    bar.update(-done)
                    done, digest = 0, hashlib.sha256()
                with part.open("ab" if done else "wb") as out:
                    while block := response.read(CHUNK):
                        out.write(block)
                        digest.update(block)
                        done += len(block)
                        bar.update(len(block))
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if attempt == ATTEMPTS:
                raise ConnectionError(f"{name}: {error}. Check the connection and press Download again.") from error
            print(f"{name}: {error}; retrying ({attempt}/{ATTEMPTS - 1})", flush=True)
            time.sleep(2 * attempt)
    if done != size or digest.hexdigest() != sha256:
        part.unlink(missing_ok=True)
        raise ValueError(f"{name} arrived damaged (size {done} of {size} or checksum differs); "
                         "press Download again.")
    part.replace(folder / name)
    print(f"Downloaded {name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True, help="models folder")
    parser.add_argument("--only", nargs="+", metavar="FILE", help="download just these weight files")
    args = parser.parse_args()
    folder = args.models
    folder.mkdir(parents=True, exist_ok=True)

    for config in sorted((HERE / "configs").glob("*.yaml")):
        if not (folder / config.name).is_file():
            shutil.copy2(config, folder / config.name)
            print(f"Copied config {config.name}", flush=True)

    wanted = [item for item in WEIGHTS if not args.only or item[0] in args.only]
    missing = [item for item in wanted if not present(folder / item[0], item[2])]
    if not missing:
        print("All models are already downloaded.", flush=True)
        print("DONE", flush=True)
        return
    total = sum(size for _, _, size, _ in missing)
    partial = sum(min((folder / f"{name}.part").stat().st_size, size)
                  for name, _, size, _ in missing if (folder / f"{name}.part").is_file())
    free = shutil.disk_usage(folder).free
    if free < total - partial + (64 << 20):
        raise OSError(f"Not enough disk space in {folder}: need {(total - partial) / 2**30:.1f} GB, "
                      f"free {free / 2**30:.1f} GB.")
    print(f"Downloading {len(missing)} models, {total / 2**30:.2f} GB, into {folder}", flush=True)

    from tqdm import tqdm
    with tqdm(total=total, unit="B", unit_scale=True, unit_divisor=1024, desc="Models",
              mininterval=0.5) as bar:
        for name, url, size, sha256 in missing:
            fetch(name, url, size, sha256, folder, bar)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
