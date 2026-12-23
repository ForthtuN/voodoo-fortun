# Training only: no profile input, no launcher build, no installation and no game files.
$ErrorActionPreference = 'Stop'
if ($env:GITHUB_ACTIONS -cne 'true' -or $env:RUNNER_ENVIRONMENT -ne 'github-hosted' -or
    $env:RUNNER_OS -ne 'Windows' -or $env:GITHUB_REF -cne 'refs/heads/main') { throw 'GitHub Windows main only.' }
$tc = '1.100.1-x86_64-pc-windows-msvc'
$target = 'x86_64-pc-windows-msvc'
$src = Join-Path $env:RUNNER_TEMP 'fortun-source'
$proof = Get-Content -Raw -LiteralPath (Join-Path $env:RUNNER_TEMP 'fortun-proof/source.json') | ConvertFrom-Json
Set-Location -LiteralPath $src
if ($proof.review_commit -cne $env:GITHUB_SHA -or $proof.built_commit -cne (git rev-parse HEAD) -or
    $proof.built_tree -cne (git rev-parse 'HEAD^{tree}') -or $proof.base_commit -cne (git rev-parse 'HEAD^') -or
    $proof.base_commit -cne '330ec3044bb28214297d22537148ecd81efd78fd' -or (git status --porcelain)) {
    throw 'Training source provenance mismatch.'
}
rustup toolchain install $tc --profile minimal --component llvm-tools-preview
if ($LASTEXITCODE) { throw 'Pinned toolchain unavailable.' }
$sysroot = (rustc "+$tc" --print sysroot).Trim()
$tools = Join-Path $sysroot "lib/rustlib/$target/bin"
$linker = Join-Path $tools 'rust-lld.exe'
$llvm = Join-Path $tools 'llvm-profdata.exe'
if (!(Test-Path -LiteralPath $linker -PathType Leaf) -or !(Test-Path -LiteralPath $llvm -PathType Leaf)) {
    throw 'Pinned linker/profile tooling unavailable.'
}
# Explicit x64 MSVC/SDK library paths when invoking the bundled lld directly.
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if ($LASTEXITCODE -or !$vs) { throw 'MSVC libraries unavailable.' }
Import-Module (Join-Path $vs 'Common7/Tools/Microsoft.VisualStudio.DevShell.dll')
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
$env:VODKA_BUILD_ID = $proof.built_commit.Substring(0,12) + '-' + [DateTime]::UtcNow.ToString('yyyyMMddHHmmss')
$env:CARGO_TARGET_DIR = Join-Path $env:RUNNER_TEMP 'fortun-training-target'
$env:CARGO_PROFILE_RELEASE_LTO = 'fat'
$env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = '1'
$env:CARGO_INCREMENTAL = '0'
$env:RUSTFLAGS = $null
$defaultRaw = Join-Path $env:RUNNER_TEMP 'fortun-training-default'
$env:CARGO_ENCODED_RUSTFLAGS = @('-Ctarget-cpu=x86-64-v3', "-Cprofile-generate=$defaultRaw",
    '--cfg=vodka_pgo_training', "-Clinker=$linker", '-Clinker-flavor=lld-link', '-Clink-arg=/build-id') -join [char]31
$log = Join-Path $env:RUNNER_TEMP 'fortun-training-build.log'
cargo "+$tc" build --release --locked --target $target -p larp --bin vodka *> $log
if ($LASTEXITCODE) {
    $codes = @(Select-String -LiteralPath $log -Pattern '\b(?:E\d{4}|LNK\d{4}|MSB\d{4})\b|unknown argument|unknown linker flavor|linking with|unresolved external symbol|undefined symbol|could not compile' -AllMatches |
      ForEach-Object { $_.Matches.Value } | Sort-Object -Unique)
    throw "Training compilation failed ($($codes -join ', '))."
}
$exe = Join-Path $env:CARGO_TARGET_DIR "$target/release/vodka.exe"
$body = [Text.Encoding]::Latin1.GetString([IO.File]::ReadAllBytes($exe))
$markers = @([regex]::Matches($body, 'VODKA-BUILD-ID:([0-9a-f]{12}-[0-9]{14});') |
    ForEach-Object { $_.Groups[1].Value } | Sort-Object -Unique)
if ($markers.Count -ne 1 -or $markers[0] -cne $env:VODKA_BUILD_ID -or !$body.Contains('VODKA-CPU:x86-64-v3;')) {
    throw 'Training EXE identity or CPU marker mismatch.'
}
$hash = (Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash
$smoke = New-Item -ItemType Directory -Path (Join-Path $env:RUNNER_TEMP 'fortun-training-smoke')
$env:LLVM_PROFILE_FILE = Join-Path $smoke.FullName 'smoke-%p.profraw'
try {
    & $exe --help *> (Join-Path $env:RUNNER_TEMP 'fortun-training-smoke.log')
    if ($LASTEXITCODE) { throw 'Instrumented help smoke failed.' }
    $raw = @(Get-ChildItem -LiteralPath $smoke.FullName -File)
    if ($raw.Count -ne 1 -or $raw[0].Name -cnotmatch '^smoke-[0-9]+\.profraw$' -or $raw[0].Length -le 0) {
        throw 'Training EXE did not produce exactly one fresh smoke profile.'
    }
    $data = @(& $llvm show --binary-ids $raw[0].FullName 2>$null)
    if ($LASTEXITCODE) { throw 'Pinned LLVM cannot read the smoke profile.' }
    $lines = @($data | ForEach-Object { ([string]$_).Trim() } | Where-Object { $_ })
    $i = [Array]::IndexOf($lines, 'Binary IDs:')
    if ($i -lt 0 -or $lines.Count -ne $i+2 -or $lines[$i+1] -cnotmatch '^[0-9a-fA-F]{32}$' -or $lines[$i+1] -match '^0+$') {
        throw 'No unique nonzero COFF profile binary ID attested; training artifact withheld.'
    }
    $binaryId = $lines[$i+1].ToLowerInvariant()
} finally {
    $env:LLVM_PROFILE_FILE = $null
    Get-ChildItem -LiteralPath $smoke.FullName -File | Remove-Item -Force
}
if ((Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash -cne $hash) { throw 'Training EXE changed.' }
$out = New-Item -ItemType Directory -Path (Join-Path $env:RUNNER_TEMP 'fortun-training-delivery')
$delivered = Join-Path $out.FullName 'vodka-training.exe'
Copy-Item -LiteralPath $exe -Destination $delivered
if ((Get-FileHash -LiteralPath $delivered -Algorithm SHA256).Hash -cne $hash) { throw 'Delivery copy mismatch.' }
[ordered]@{
    kind='instrumented-training-only'; commit=$proof.built_commit; review_commit=$proof.review_commit
    source_tree=$proof.built_tree; base_commit=$proof.base_commit; manifest_sha256=$proof.manifest_sha256
    run_id=$env:GITHUB_RUN_ID; run_attempt=$env:GITHUB_RUN_ATTEMPT; build_id=$env:VODKA_BUILD_ID
    exe_sha256=$hash; profile_binary_id=$binaryId; rustc=((rustc "+$tc" -vV) -join "`n")
    target=$target; cpu='x86-64-v3'; lto='fat'; codegen_units=1
} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $out.FullName 'PGO-TRAINING.json') -Encoding utf8
Write-Host 'Instrumented runtime and binary ID verified. Smoke counters discarded; no gameplay profile created.'
