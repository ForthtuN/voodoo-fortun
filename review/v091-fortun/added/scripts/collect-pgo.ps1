[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$TrainingMetadata,
    [Parameter(Mandatory)][string]$TrainingExe,
    [Parameter(Mandatory)][string]$RawDir,
    [Parameter(Mandatory)][string]$OutputDir
)
$ErrorActionPreference = 'Stop'
# No build, game start, or upload here. Only package the user's selected PGO counters.
$meta = Get-Content -LiteralPath $TrainingMetadata -Raw | ConvertFrom-Json
if ($meta.commit -cnotmatch '^[a-f0-9]{40}$' -or [string]$meta.run_id -notmatch '^[0-9]+$' -or
    $meta.build_id -cnotmatch ('^'+$meta.commit.Substring(0,12)+'-\d{14}$') -or
    (Get-FileHash -LiteralPath $TrainingExe).Hash -cne $meta.exe_sha256) { throw 'Training executable identity mismatch.' }
if (Get-Process vodka -ErrorAction SilentlyContinue) { throw 'Close the game normally before collecting profiles.' }
$raw = @(Get-ChildItem -LiteralPath $RawDir -File -Filter 'play-*.profraw')
if (-not $raw.Count -or $raw.Count -gt 100 -or ($raw | Where-Object { $_.Length -le 0 -or $_.Name -cnotmatch '^play-[0-9A-Za-z_-]+\.profraw$' })) {
    throw 'No valid gameplay profiles. Use a fresh profile folder for this training build.'
}
if (($raw | Measure-Object -Property Length -Sum).Sum -gt 512MB) { throw 'Raw profiles exceed size limit.' }
. (Join-Path $PSScriptRoot 'pgo-raw-identity.ps1')
$llvm = Join-Path ((rustc --print sysroot).Trim()) 'lib/rustlib/x86_64-pc-windows-msvc/bin/llvm-profdata.exe'
if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $llvm -PathType Leaf)) { throw 'Matching Rust LLVM tools are missing.' }
if (Test-Path -LiteralPath $OutputDir) { throw 'Collection directory must be new.' }
$zip = Join-Path $OutputDir 'vodka-pgo-raw.zip'
# Keep the checked files read-only to other Windows opens through compression.
$held = [Collections.Generic.List[IO.FileStream]]::new()
try {
    foreach ($file in $raw) {
        $held.Add([IO.File]::Open($file.FullName, 'Open', 'Read', 'Read'))
    }
    Assert-PgoRawBuildId $llvm ([string]$meta.profile_binary_id) @($raw.FullName)
    New-Item -ItemType Directory -Path $OutputDir | Out-Null
    Compress-Archive -LiteralPath $raw.FullName -DestinationPath $zip
} finally {
    foreach ($handle in $held) { $handle.Dispose() }
}
[ordered]@{
    commit = $meta.commit
    run_id = [string]$meta.run_id
    build_id = $meta.build_id
    exe_sha256 = $meta.exe_sha256
    archive_sha256 = (Get-FileHash -LiteralPath $zip).Hash
} | ConvertTo-Json | Set-Content (Join-Path $OutputDir 'PGO-COLLECTION.json') -Encoding utf8
Write-Host "Prepared $($raw.Count) raw profiles only. Upload to private draft pgo-profile-$($meta.commit)-$($meta.run_id)."
