# Make dist\JetRacer-Lidar-<date>.zip: everything needed to run on any JetRacer from any Windows laptop.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$stage = Join-Path ([System.IO.Path]::GetTempPath()) "jnc_pack_$PID\JetRacer-Lidar"
New-Item -ItemType Directory -Force $stage | Out-Null
foreach ($item in 'lai_lidar.bat', 'xem_xe.bat', 'xoa_code.bat', 'HUONG_DAN.txt') { Copy-Item (Join-Path $root $item) $stage }
foreach ($item in 'common', 'lidar_drive', 'viewer') {
    New-Item -ItemType Directory -Force "$stage\$item" | Out-Null
    Get-ChildItem (Join-Path $root $item) -File | Copy-Item -Destination "$stage\$item"
}
New-Item -ItemType Directory -Force "$stage\laptop" | Out-Null
Copy-Item (Join-Path $root 'laptop\run.ps1'), (Join-Path $root 'laptop\capture.py') "$stage\laptop"
if (Test-Path (Join-Path $root 'cars')) { Copy-Item (Join-Path $root 'cars') $stage -Recurse }
New-Item -ItemType Directory -Force (Join-Path $root 'dist') | Out-Null
$zip = Join-Path $root "dist\JetRacer-Lidar-$(Get-Date -Format 'yyyyMMdd_HHmm').zip"
Compress-Archive -Path $stage -DestinationPath $zip -Force
Remove-Item -Recurse -Force (Split-Path $stage -Parent)
Write-Host "Da dong goi: $zip"
