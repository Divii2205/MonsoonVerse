# Pack the code needed for training into a zip for a Kaggle dataset upload.
#   .\scripts\pack_kaggle.ps1        -> ..\kaggle_upload\monsoonverse_code.zip  (outside the repo)
# Entry names use forward slashes (Kaggle rejects the backslashes Compress-Archive writes on Windows PowerShell).
Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem

$Repo = (Resolve-Path "$PSScriptRoot\..").Path
$Out = Join-Path (Resolve-Path "$Repo\..").Path "kaggle_upload"
New-Item -ItemType Directory -Force $Out | Out-Null
$Zip = Join-Path $Out "monsoonverse_code.zip"
if (Test-Path $Zip) { Remove-Item -Force $Zip }

$Items = "serve.py", "monsoonverse", "train", "eval", "docs", "weights", "kaggle", "requirements.txt", "requirements-dev.txt"
$Files = foreach ($item in $Items) {
    $p = Join-Path $Repo $item
    if (Test-Path $p -PathType Leaf) { Get-Item $p }
    elseif (Test-Path $p) { Get-ChildItem -Recurse -File $p | Where-Object { $_.FullName -notmatch "\\__pycache__\\" } }
}

$Archive = [System.IO.Compression.ZipFile]::Open($Zip, [System.IO.Compression.ZipArchiveMode]::Create)
try {
    foreach ($f in $Files) {
        $rel = "MonsoonVerse/" + $f.FullName.Substring($Repo.Length + 1).Replace("\", "/")
        [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($Archive, $f.FullName, $rel) | Out-Null
    }
} finally { $Archive.Dispose() }
Write-Output "wrote $Zip ($($Files.Count) files)"
