# Sets up the Python side of Piston next to this script:
#   work\msst-env      Python 3.12 venv with torch 2.8 (CUDA 12.6) and backend\requirements.txt
#   work\msst-source   ZFTurbo Music-Source-Separation-Training at the pinned commit
#   work\deformer-source  Meta's DeFormer at the pinned commit (code and weights CC-BY-NC 4.0)
# Safe to run again: finished steps are skipped, packages are only fixed up.
# Models are not downloaded here; Download all in Piston fetches them.
# Usage: setup.cmd (double-click), or powershell -ExecutionPolicy Bypass -File setup.ps1
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"  # Invoke-WebRequest is many times slower with the progress bar

$MsstCommit = "050cae7345f4ac1e1e27e066c2c5cdc0a2cdb679"
$DeformerCommit = "5adac7a7b51dab825457565a207fcfaae3d838cd"
$TorchVersion = "2.8.0"
$Root = $PSScriptRoot
$Work = Join-Path $Root "work"
$Venv = Join-Path $Work "msst-env"
$Python = Join-Path $Venv "Scripts\python.exe"

function Step($text) { Write-Host "`n== $text" -ForegroundColor Cyan }
function Check($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)" } }

New-Item -ItemType Directory -Force $Work | Out-Null

Step "uv (Python installer)"
$uv = Get-Command uv -ErrorAction SilentlyContinue
if ($uv) {
    $uv = $uv.Source
} else {
    $uv = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
    if (-not (Test-Path $uv)) {
        Write-Host "Installing uv from astral.sh"
        powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
        Check "uv install"
    }
}
& $uv --version; Check "uv"

function Runs($exe) {
    # A venv copied from another computer still has Scripts\python.exe, but it points at a
    # Python that does not exist here ("No Python at ..."). Continue: a failing native command
    # must not stop the script.
    $ErrorActionPreference = "Continue"
    try { & $exe -c "import sys" *> $null; return $LASTEXITCODE -eq 0 } catch { return $false }
}

Step "Python 3.12 venv in work\msst-env"
if ((Test-Path $Python) -and -not (Runs $Python)) {
    Write-Host "work\msst-env does not start on this computer (copied from another one?); making a new one" -ForegroundColor Yellow
    Remove-Item -Recurse -Force $Venv
}
if (Test-Path $Python) {
    Write-Host "already there"
} else {
    # uv's own Python build: the same on every machine, unlike a Store or conda Python.
    & $uv venv $Venv --python 3.12 --python-preference only-managed; Check "uv venv"
}

Step "torch $TorchVersion"
& $uv pip install --python $Python "torch==$TorchVersion+cu126" "torchaudio==$TorchVersion+cu126" --index-url https://download.pytorch.org/whl/cu126
Check "torch install"

Step "backend packages (backend\requirements.txt)"
# The list is a full freeze of a working environment, so it is installed as is: audio-separator
# pins samplerate==0.1.0, while the environment runs (and was tested with) 0.2.1.
& $uv pip install --python $Python --no-deps -r (Join-Path $Root "backend\requirements.txt")
Check "requirements install"

function Get-Source($name, $repo, $commit, $folder, $marker, $commitFile) {
    # GitHub's zip of one commit, unpacked into work\<folder>; skipped when that commit is there.
    Step "$name source at $($commit.Substring(0, 7))"
    $source = Join-Path $Work $folder
    $file = Join-Path $Work $commitFile
    $current = if (Test-Path $file) { (Get-Content $file -Raw).Trim() } else { "" }
    if ((Test-Path (Join-Path $source $marker)) -and $current -eq $commit) {
        Write-Host "already there"
        return
    }
    $zip = Join-Path $Work "$folder.zip"
    $unpacked = Join-Path $Work "$folder-unpacked"
    Invoke-WebRequest "https://github.com/$repo/archive/$commit.zip" -OutFile $zip -UseBasicParsing
    if (Test-Path $unpacked) { Remove-Item -Recurse -Force $unpacked }
    Expand-Archive $zip $unpacked
    if (Test-Path $source) { Remove-Item -Recurse -Force $source }
    Move-Item (Get-ChildItem $unpacked -Directory | Select-Object -First 1).FullName $source
    Remove-Item -Recurse -Force $unpacked, $zip
    Set-Content -Path $file -Value $commit -Encoding ascii
}

Get-Source "MSST" "ZFTurbo/Music-Source-Separation-Training" $MsstCommit "msst-source" "inference.py" "source-commit.txt"
Get-Source "DeFormer" "facebookresearch/DeFormer" $DeformerCommit "deformer-source" "deformer\inference.py" "deformer-commit.txt"

Step "Check"
& $Python -c "import torch, audio_separator, librosa; print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available())"
Check "import check"
& $Python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"
if ($LASTEXITCODE -ne 0) {
    Write-Host "CUDA is not available: Piston needs an NVIDIA GPU with a current driver." -ForegroundColor Yellow
}

Write-Host "`nDone. Start Piston (Piston.exe or target\release\msst-gui.exe); Download all fetches the models." -ForegroundColor Green
