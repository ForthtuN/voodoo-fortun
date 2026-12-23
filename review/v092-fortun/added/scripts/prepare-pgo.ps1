[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[0-9]+$')][string]$TrainingRunId,
    [Parameter(Mandatory)][ValidatePattern('^[a-f0-9]{40}$')][string]$Commit,
    [Parameter(Mandatory)][string]$OutputDir
)
$ErrorActionPreference = 'Stop'
if ($env:GITHUB_ACTIONS -cne 'true' -or (git rev-parse HEAD).Trim() -cne $env:GITHUB_SHA) { throw 'PGO merge is CI-only for the exact checkout.' }
if ($env:GITHUB_SHA -cne $Commit) {
    $reuse = $env:GITHUB_REPOSITORY -ieq 'ForthtuN/vodka' -and
        $env:GITHUB_REF -ceq 'refs/heads/work/vodka-v090-fortun' -and
        $Commit -ceq '18ed43dc9b67b97da0b21523648676093f0ef63d' -and $TrainingRunId -ceq '49965970304'
    git merge-base --is-ancestor $Commit HEAD
    if (-not $reuse -or $LASTEXITCODE -ne 0) { throw 'Profile reuse is limited to the approved version branch and pinned ancestor.' }
}
$repo = $env:GITHUB_REPOSITORY
$run = gh run view $TrainingRunId --repo $repo --json headSha,status,conclusion,workflowName | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or $run.headSha -cne $Commit -or $run.status -ne 'completed' -or
    $run.conclusion -ne 'success' -or $run.workflowName -ne 'Vodka Windows custom validation') {
    throw 'The exact training build must have passed its full validation workflow.'
}
if (Test-Path -LiteralPath $OutputDir) { throw 'PGO output directory must be new.' }
New-Item -ItemType Directory -Path $OutputDir | Out-Null
$training = Join-Path $OutputDir 'training'
$incoming = Join-Path $OutputDir 'incoming'
New-Item -ItemType Directory -Path $training,$incoming | Out-Null
gh run download $TrainingRunId --repo $repo --name "vodka-v077-custom-training-$Commit" --dir $training | Out-Host
if ($LASTEXITCODE -ne 0) { throw 'Cannot retrieve the verified training artifact.' }
$meta = Get-Content -LiteralPath (Join-Path $training 'PGO-TRAINING.json') -Raw | ConvertFrom-Json
$compiler = (rustc -vV) -join "`n"
if ($meta.commit -cne $Commit -or [string]$meta.run_id -cne $TrainingRunId -or
    $meta.rustc -cne $compiler -or $meta.target -ne 'x86_64-pc-windows-msvc' -or $meta.cpu -ne 'x86-64-v3' -or
    (Get-FileHash -LiteralPath (Join-Path $training 'vodka.exe')).Hash -cne $meta.exe_sha256) {
    throw 'Training artifact provenance or toolchain mismatch.'
}
$tag = "pgo-profile-$Commit-$TrainingRunId"
$draft = gh release view $tag --repo $repo --json isDraft,tagName | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or -not $draft.isDraft -or $draft.tagName -cne $tag) { throw 'PGO profile must be in the matching private draft.' }
gh release download $tag --repo $repo --pattern 'vodka-pgo-raw.zip' --pattern 'PGO-COLLECTION.json' --dir $incoming | Out-Host
if ($LASTEXITCODE -ne 0) { throw 'Missing collected gameplay profile.' }
$collection = Get-Content -LiteralPath (Join-Path $incoming 'PGO-COLLECTION.json') -Raw | ConvertFrom-Json
$zip = Join-Path $incoming 'vodka-pgo-raw.zip'
if ($collection.commit -cne $Commit -or [string]$collection.run_id -cne $TrainingRunId -or
    $collection.build_id -cne $meta.build_id -or $collection.exe_sha256 -cne $meta.exe_sha256 -or
    (Get-FileHash -LiteralPath $zip).Hash -cne $collection.archive_sha256) {
    throw 'Collected profiles do not match the verified instrumented build.'
}
$rawDir = Join-Path $OutputDir 'raw'
New-Item -ItemType Directory -Path $rawDir | Out-Null
Add-Type -AssemblyName System.IO.Compression.FileSystem
$archive = [IO.Compression.ZipFile]::OpenRead($zip)
try {
    $entries = @($archive.Entries)
    if (-not $entries.Count -or $entries.Count -gt 100) { throw 'Invalid raw profile count.' }
    $total = 0L
    foreach ($entry in $entries) {
        if ($entry.FullName -cnotmatch '^play-[0-9A-Za-z_-]+\.profraw$' -or $entry.Length -le 0) { throw 'Only gameplay raw profile files are allowed.' }
        $total += $entry.Length
        if ($total -gt 512MB) { throw 'Profile archive exceeds size limit.' }
        $target = Join-Path $rawDir $entry.FullName
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry,$target,$false)
    }
} finally { $archive.Dispose() }
$raw = @(Get-ChildItem -LiteralPath $rawDir -File -Filter '*.profraw')
$llvm = Join-Path ((rustc --print sysroot).Trim()) 'lib/rustlib/x86_64-pc-windows-msvc/bin/llvm-profdata.exe'
if (-not (Test-Path -LiteralPath $llvm -PathType Leaf)) { throw 'Matching Rust LLVM tools are missing.' }
. (Join-Path $PSScriptRoot 'pgo-raw-identity.ps1')
# Recheck each extracted member against CI's artifact, not collector claims.
Assert-PgoRawBuildId $llvm ([string]$meta.profile_binary_id) @($raw.FullName)
$merged = Join-Path $OutputDir 'vodka.profdata'
& $llvm merge -o $merged @($raw.FullName) | Out-Host
if ($LASTEXITCODE -ne 0) { throw 'Profile merge failed.' }
$summary = (& $llvm show --counts $merged) -join "`n"
if ($LASTEXITCODE -ne 0 -or $summary -notmatch 'Total functions:\s*([0-9]+)' -or [long]$Matches[1] -lt 1000) { throw 'Profile has too little function data.' }
if ($summary -notmatch 'Maximum function count:\s*([0-9]+)' -or [long]$Matches[1] -lt 10000) { throw 'Profile has too little execution data.' }
Write-Host $summary
[ordered]@{
    commit = $Commit
    training_run_id = $TrainingRunId
    training_build_id = $meta.build_id
    target = $meta.target
    rustc = $compiler
    raw_count = $raw.Count
    archive_sha256 = $collection.archive_sha256
    profile_sha256 = (Get-FileHash -LiteralPath $merged).Hash
    summary = $summary
} | ConvertTo-Json | Set-Content (Join-Path $OutputDir 'PGO-PROFILE.json') -Encoding utf8
# Only the path goes to the caller's success stream.
Write-Output $merged
