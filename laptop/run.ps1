# Run the lidar project on any JetRacer, then remove it from the car again.
#   run.ps1 -Jetson 10.3.72.103 -Mode lai      drive (the car moves only after "Chay" is pressed on the page)
#   run.ps1 -Jetson 10.3.72.103 -Mode xem      map and preview only, never moves the car
#   run.ps1 -Jetson 10.3.72.103 -Mode camera   live camera and lidar page, lens calibration
#   run.ps1 -Jetson 10.3.72.103 -Mode xoa      stop everything of this project and remove every trace
# The code runs from /tmp on the car. Maps and logs come back to data\runs, and
# what was learned about the car (lidar direction, steering) to cars\<name>.json.
param(
    [Parameter(Mandatory = $true)][string]$Jetson,
    [ValidateSet('lai', 'xem', 'camera', 'xoa')][string]$Mode = 'xem',
    [ValidatePattern('^[a-z_][a-z0-9_-]*$')][string]$User = 'jetson'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$address = $null
if (-not [System.Net.IPAddress]::TryParse($Jetson, [ref]$address)) { throw "Dia chi IP khong hop le: $Jetson" }
$car = "$User@$Jetson"
$options = @('-o', 'ConnectTimeout=10', '-o', 'LogLevel=ERROR', '-o', 'StrictHostKeyChecking=accept-new',
    '-o', 'ServerAliveInterval=5', '-o', 'ServerAliveCountMax=4')    # notice within 20 s when the car is gone

function Invoke-Car([string]$Command) { & ssh.exe @options -o BatchMode=yes $car $Command }

# --- connection -------------------------------------------------------------
$socket = New-Object System.Net.Sockets.TcpClient
try { if (-not $socket.ConnectAsync($Jetson, 22).Wait(8000)) { throw 'qua lau' } }
catch { throw "Khong thay xe $Jetson. Kiem tra xe da bat, dung IP va cung mang Wi-Fi." }
finally { $socket.Close() }

$tag = 'jnc-tam'          # marks the temporary key on the car
Invoke-Car 'true'
if ($LASTEXITCODE -ne 0) {
    $public = Get-ChildItem (Join-Path $HOME '.ssh') -Filter 'id_*.pub' -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $public) {
        New-Item -ItemType Directory -Force (Join-Path $HOME '.ssh') | Out-Null
        & ssh-keygen.exe -q -t ed25519 -N '""' -f (Join-Path $HOME '.ssh\id_ed25519')
        $public = Get-Item (Join-Path $HOME '.ssh\id_ed25519.pub')
    }
    $key = ((Get-Content $public.FullName -TotalCount 1) -split ' ')[0..1] -join ' '
    Write-Host "Nhap mat khau cua xe mot lan (khoa tam se duoc xoa khi xong)."
    & ssh.exe @options $car "umask 077; mkdir -p ~/.ssh; echo '$key $tag' >> ~/.ssh/authorized_keys"
    Invoke-Car 'true'
    if ($LASTEXITCODE -ne 0) { throw "Khong dang nhap duoc. Neu o tren bao HOST IDENTIFICATION HAS CHANGED, chay: ssh-keygen -R $Jetson" }
}
$name = (Invoke-Car 'hostname' | Select-Object -First 1) -replace '[^A-Za-z0-9_-]', ''
if (-not $name) { throw 'Khong doc duoc ten xe.' }
Write-Host "Da ket noi xe $name ($Jetson)."
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'

# --- run ----------------------------------------------------------------------
if ($Mode -ne 'xoa') {
    $common = 'common\ros_env.sh', 'common\ros_io.py', 'common\lidar_a1.py', 'common\lidar_on.sh'
    if ($Mode -eq 'camera') {
        $files = $common + @('viewer\view.py', 'viewer\index.html', 'viewer\calib.py', 'viewer\calib.html', 'viewer\camera.py', 'viewer\start_view.sh')
        $start = 'start_view.sh'; $port = 8091
    } else {
        $files = $common + @('lidar_drive\config.json', 'lidar_drive\slam.py', 'lidar_drive\planner.py', 'lidar_drive\driver.py',
            'lidar_drive\drive_lidar.py', 'lidar_drive\motion.py', 'lidar_drive\lidar.html', 'lidar_drive\start_lidar.sh')
        $start = 'start_lidar.sh'; $port = 8092
        if ($Mode -eq 'xem') { $start += ' --lidar-only' }
    }
    $files = $files | ForEach-Object { Join-Path $root $_ }
    $url = "http://${Jetson}:$port/"
    Write-Host "Trang: $url   (tu mo khi san sang). Ctrl+C de tat va xoa code khoi xe."
    $wait = "for(`$i=0;`$i -lt 90;`$i++){Start-Sleep 2;try{Invoke-WebRequest '${url}api/state' -UseBasicParsing -TimeoutSec 2|Out-Null;Start-Process '$url';break}catch{}}"
    Start-Process powershell.exe -WindowStyle Hidden -ArgumentList '-NoProfile', '-Command', $wait
    $boot = Invoke-Car 'cat /proc/sys/kernel/random/boot_id'
    for ($round = 1; ; $round++) {
        $folder = "/tmp/jnc_${Mode}_${stamp}_$round"
        Invoke-Car "mkdir -p $folder"
        if ($LASTEXITCODE -ne 0) { throw 'Khong tao duoc thu muc tren xe.' }
        & scp.exe -q @options $files "${car}:$folder/"
        if ($LASTEXITCODE -ne 0) { throw 'Khong gui duoc file len xe.' }
        $profile_ = Join-Path $root "cars\$name.json"
        if (Test-Path $profile_) { & scp.exe -q @options $profile_ "${car}:$folder/car.json" }
        # A short Wi-Fi gap must not end the run: give up only after 60 s of silence.
        & ssh.exe -tt -o ServerAliveCountMax=12 @options $car "sed -i 's/\r`$//' $folder/*.sh; bash $folder/$start"
        if ($LASTEXITCODE -notin 255, -1 -or $round -ge 6) { break }      # 255 or -1: the connection broke

        Write-Host ''
        Write-Host 'Mat ket noi voi xe. Dang cho xe tro lai (Ctrl+C de thoi)...'
        $now = $null
        for ($i = 0; $i -lt 30 -and -not $now; $i++) {
            Start-Sleep 3
            $now = Invoke-Car 'cat /proc/sys/kernel/random/boot_id'
        }
        if (-not $now) { Write-Host 'Khong thay xe tro lai.'; break }
        if ($now -ne $boot) {
            $boot = $now
            Write-Host '*** XE VUA KHOI DONG LAI: mat nguon giua chung. Sac day pin, kiem tra giac cam pin. ***'
            Start-Sleep 8                                          # let its own services come up
        } else {
            Invoke-Car "pkill -TERM -f '[j]nc_[a-z_0-9]*/start_'; for i in `$(seq 1 30); do [ -d $folder ] || break; sleep 0.5; done"
        }
        Write-Host 'Chay lai tu dau. Trang tu noi lai, bam Chay de xe di tiep.'
    }
}

# --- clean up --------------------------------------------------------------------
Write-Host ''
Write-Host 'Don dep tren xe...'
$running = "pgrep -f '[j]nc_[a-z_0-9]*/(drive_lidar|view).py' >/dev/null"
if ($Mode -eq 'xoa') {
    Invoke-Car ("pkill -TERM -f '[j]nc_[a-z_0-9]*/(drive_lidar|view).py'; for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do " +
        "pgrep -f '[j]nc_[a-z_0-9]*/' >/dev/null || break; sleep 0.5; done; pkill -TERM -f '[j]nc_[a-z_0-9]*/lidar_a1.py'; sleep 1")
}
Invoke-Car $running
if ($LASTEXITCODE -eq 0) {
    if ($Mode -ne 'xoa') { Invoke-Car "rm -rf $folder" }
    Write-Host 'Con mot cua so khac cua du an dang chay tren xe. Tat no thi du lieu moi duoc tai ve va xoa not.'
    exit 0
}
$kept = $false
$found = Invoke-Car 'cd ~/jnc_data 2>/dev/null && ls -d lidar_runs camera_calib logs car.json 2>/dev/null'
if ($found) {
    $target = Join-Path $root "data\runs\${name}_$stamp"
    New-Item -ItemType Directory -Force $target | Out-Null
    foreach ($item in $found) {
        & scp.exe -q -r @options "${car}:jnc_data/$item" $target    # no trailing \: it would escape the quote
        if ($LASTEXITCODE -eq 0) { Invoke-Car "rm -rf ~/jnc_data/$item" }
        else { $kept = $true; Write-Host "Chua tai duoc $item, van giu tren xe." }
    }
    $new = Join-Path $target 'car.json'
    if (Test-Path $new) {
        New-Item -ItemType Directory -Force (Join-Path $root 'cars') | Out-Null
        # Add what this run learned to what was known; never drop older values.
        $file = Join-Path $root "cars\$name.json"
        $all = New-Object PSObject
        foreach ($source in @($file, $new)) {
            if (-not (Test-Path $source)) { continue }
            foreach ($section in (Get-Content $source -Raw | ConvertFrom-Json).PSObject.Properties) {
                if (-not $all.PSObject.Properties[$section.Name]) { $all | Add-Member $section.Name (New-Object PSObject) }
                foreach ($value in $section.Value.PSObject.Properties) { $all.($section.Name) | Add-Member $value.Name $value.Value -Force }
            }
        }
        [System.IO.File]::WriteAllText($file, ($all | ConvertTo-Json -Depth 5))
        Write-Host "Da nho thong so cua xe vao cars\$name.json"
    }
    Write-Host "Ban do va du lieu: $target"
}
# ~/jnc_lidar and ~/jnc_viewer: where earlier versions of this project put the code.
Invoke-Car "rm -rf /tmp/jnc_* /tmp/jnc-py2-shim ~/jnc_lidar ~/jnc_viewer; rmdir ~/jnc_data 2>/dev/null; ls -d /tmp/jnc* ~/jnc* 2>/dev/null; true" |
    ForEach-Object { Write-Host "Con lai tren xe: $_" }
$clean = $LASTEXITCODE -eq 0
if ($clean -and -not $kept) {
    Invoke-Car "[ -f ~/.ssh/authorized_keys ] && sed -i '/ $tag`$/d' ~/.ssh/authorized_keys; true"
    Write-Host "Da xoa sach code khoi xe $name."
} else { Write-Host "CHUA xoa het (mat mang?). Chay lai: xoa_code.bat $Jetson" }
