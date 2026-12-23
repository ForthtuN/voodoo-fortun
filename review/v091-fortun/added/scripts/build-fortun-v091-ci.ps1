[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$PgoProfdata,
    [Parameter(Mandatory)][string]$OfficialArchive
)
$ErrorActionPreference = 'Stop'
if ($env:GITHUB_ACTIONS -cne 'true') { throw 'Run this only in the approved GitHub Actions workflow, not on a local PC.' }
$repo = Split-Path $PSScriptRoot
$head = (git -C $repo rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $head -cne $env:GITHUB_SHA) { throw 'Use the exact reviewed CI source checkout.' }
git -C $repo merge-base --is-ancestor b97d1a94dc5a3dd8f063efb51b03c734fbf9af59 HEAD
if ($LASTEXITCODE -ne 0) { throw 'Official 0.9.1 source ancestor not found.' }
$profile = (Resolve-Path -LiteralPath $PgoProfdata).Path
if ((Get-FileHash -LiteralPath $profile -Algorithm SHA256).Hash -cne 'E08B2945B1F9A3E6724A1FF9CA2C9B651078A5210A250C0B5E25BED8D70AAE12') {
    throw 'The previously verified FortuN PGO profile is required; do not generate or substitute it.'
}
$archive = (Resolve-Path -LiteralPath $OfficialArchive).Path
& (Join-Path $PSScriptRoot 'build-release.ps1') -SkipInstaller -Toolchain '1.98.1-x86_64-pc-windows-msvc' -PgoProfdata $profile -VerifiedV091ShaderArchive $archive
if (-not $?) { throw 'Portable build failed.' }
