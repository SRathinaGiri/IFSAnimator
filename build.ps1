param(
    [switch]$Clean
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

if ($Clean) {
    if (Test-Path ".\\build") { Remove-Item -LiteralPath ".\\build" -Recurse -Force }
    if (Test-Path ".\\dist") { Remove-Item -LiteralPath ".\\dist" -Recurse -Force }
}

Write-Host "Installing PyInstaller if needed..."
python -m pip install pyinstaller

Write-Host "Building IFS Animator..."
python -m PyInstaller --noconfirm ".\\IFSAnimator.spec"

Write-Host ""
Write-Host "Build complete."
Write-Host "Executable: .\\dist\\IFS Animator\\IFS Animator.exe"
