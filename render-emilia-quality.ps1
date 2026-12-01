param(
    [UInt64]$Seed = 20261027,
    [string]$Preset = '',
    [switch]$Pag,
    [switch]$AutoGate
)

# Thin wrapper over `emilia render`; every option maps 1:1 onto the CLI.
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'scripts\EmiliaPython.ps1')
$Python = Resolve-EmiliaPython -Root $PSScriptRoot

$Arguments = @('-m', 'emilia_studio.cli', 'render', '--seed', $Seed)
if ($Preset) {
    $Arguments += @('--preset', $Preset)
}
if ($Pag) {
    $Arguments += '--pag'
}
if ($AutoGate) {
    $Arguments += '--auto-gate'
}
Push-Location -LiteralPath $PSScriptRoot
try {
    & $Python @Arguments
} finally {
    Pop-Location
}
exit $LASTEXITCODE
