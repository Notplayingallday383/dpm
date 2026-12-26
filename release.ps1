$ErrorActionPreference = 'Stop'
Set-Location -Path $PSScriptRoot

Write-Host 'Building wasm and packing @nightnetwork/dpm...'
$pack = npm pack --json | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw 'npm pack failed' }
$tgz = Join-Path $PSScriptRoot $pack[0].filename

$wasm = Join-Path $PSScriptRoot 'dist/dpm_wasm_bg.wasm'
$hash = (Get-FileHash -Algorithm SHA256 -Path $wasm).Hash

Write-Host "Created $tgz ($($pack[0].size) bytes)"
Write-Host "wasm SHA256: $hash"
