# A build ID embedded by LLVM binds counters to their instrumented image.
# Expected ID comes from the independently downloaded training artifact, never
# the collection manifest. Old artifacts/profiles without an ID fail closed.
function Assert-PgoRawBuildId([string]$Tool, [string]$ExpectedId, [string[]]$Files) {
    if ($ExpectedId -notmatch '^(?:[0-9a-fA-F]{2}){8,64}$' -or $ExpectedId -match '^0+$') {
        throw 'Training metadata lacks an LLVM profile binary ID. Do not collect or merge unbound counters.'
    }
    foreach ($file in $Files) {
        $info = & $Tool show --binary-ids $file 2>&1
        if ($LASTEXITCODE -ne 0) { throw 'LLVM cannot read a gameplay profile.' }
        $lines = @($info | ForEach-Object { ([string]$_).Trim() } | Where-Object { $_ })
        $at = [Array]::IndexOf($lines, 'Binary IDs:')
        # llvm-profdata lists one ID per line after this heading. Reject
        # empty, mixed, unrecognized or multiply attributed profiles.
        if ($at -lt 0 -or $lines.Count -ne ($at + 2) -or $lines[$at + 1] -ine $ExpectedId) {
            throw 'Gameplay profile does not identify the exact instrumented training image.'
        }
    }
}
