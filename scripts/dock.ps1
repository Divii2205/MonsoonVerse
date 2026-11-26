# Run any command inside the MonsoonVerse dev container (Linux, CPU PyTorch, kit installed).
# The repo is mounted at /work and its parent folder (holds kit_release/ and cache/, outside the repo) at /data.
#
#   .\scripts\dock.ps1 python -m train.prepare_data
#   .\scripts\dock.ps1 python -m eval.local_judge --model dap
#   .\scripts\dock.ps1 python -m pytest -q
param([Parameter(ValueFromRemainingArguments = $true)] [string[]] $Cmd)

$Repo = (Resolve-Path "$PSScriptRoot\..").Path
$Data = if ($env:MONSOON_DATA_HOST) { $env:MONSOON_DATA_HOST } else { (Resolve-Path "$Repo\..").Path }
docker run --rm -it -p 8000:8000 -v "${Repo}:/work" -v "${Data}:/data" -w /work -e PYTHONPATH=/work monsoonverse-dev @Cmd
