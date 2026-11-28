# Copy the car program to the Jetson and start it.
#   powershell -ExecutionPolicy Bypass -File laptop\deploy.ps1 -Jetson 10.3.94.32
#   ... -Camera csi        read the CSI camera directly (lower latency)
#   ... -Check             only run the setup check (and build the GPU engine)
#   ... -Full              also resend the model even if the car already has it
#   ... -Config experiments/max_speed_1.4.json   run with an experiment config on top
param(
    [string]$Jetson = '10.3.94.32',
    [ValidatePattern('^[a-z_][a-z0-9_-]*$')]
    [string]$User = 'jetson',
    [ValidateSet('', 'ros', 'csi')]
    [string]$Camera = '',
    [switch]$Check,
    [switch]$Full,
    [ValidatePattern('^$|^[A-Za-z0-9_./-]+\.json$')]
    [string]$Config = ''
)

$ErrorActionPreference = 'Stop'
$address = $null
if (-not [System.Net.IPAddress]::TryParse($Jetson, [ref]$address) -or
    $address.AddressFamily -ne [System.Net.Sockets.AddressFamily]::InterNetwork) {
    throw 'Nhap dia chi IPv4 cua Jetson, vi du -Jetson 10.3.94.32'
}
$destination = "$User@$($address.IPAddressToString)"
$car = Join-Path (Split-Path $PSScriptRoot -Parent) 'car'
if (-not (Test-Path -LiteralPath (Join-Path $car 'models\road.onnx'))) {
    throw 'Thieu car\models\road.onnx. Chay training\train.py roi chep road.onnx vao car\models.'
}

# The 13 MB model is sent only when it changed since the last copy to this car;
# otherwise only the code (about 100 KB) goes over Wi-Fi.
$modelHash = (Get-FileHash -LiteralPath (Join-Path $car 'models\road.onnx') -Algorithm SHA256).Hash
$marker = Join-Path $PSScriptRoot (".deployed-{0}.txt" -f $address.IPAddressToString)
$sendModel = $Full -or -not (Test-Path -LiteralPath $marker) -or ((Get-Content -LiteralPath $marker -Raw).Trim() -ne $modelHash)

$archive = Join-Path ([System.IO.Path]::GetTempPath()) ("jnc-car-{0}.tar.gz" -f [guid]::NewGuid().ToString('N'))
try {
    if ($sendModel) {
        & tar.exe -czf $archive --exclude=__pycache__ -C $car .
    } else {
        & tar.exe -czf $archive --exclude=__pycache__ --exclude=./models -C $car .
    }
    if ($LASTEXITCODE -ne 0) { throw 'Khong dong goi duoc thu muc car.' }
    $what = if ($sendModel) { 'code + mo hinh' } else { 'code (mo hinh da co tren xe)' }
    Write-Host "Gui $what toi $destination (nhap mat khau Jetson neu duoc hoi)."
    & scp.exe -o ConnectTimeout=6 $archive "${destination}:/tmp/jnc-car.tar.gz"
    if ($LASTEXITCODE -ne 0) { throw "Khong gui duoc file. Kiem tra IP, Wi-Fi va mat khau SSH." }
    Set-Content -LiteralPath $marker -Value $modelHash

    $keep = if ($sendModel) { '' } else { '! -name models ' }
    $install = 'set -e; d=$HOME/jetson_nano_claude; mkdir -p $d; find $d -mindepth 1 -maxdepth 1 ' + $keep +
               '-exec rm -rf {} +; tar -xzf /tmp/jnc-car.tar.gz -C $d; rm -f /tmp/jnc-car.tar.gz; ' +
               'if [ ! -f $d/models/road.onnx ]; then echo Thieu mo hinh tren xe. Chay lai voi -Full.; exit 3; fi; '
    if ($Check) {
        $run = 'bash $d/setup_check.sh --build'
    } else {
        $run = 'bash $d/start.sh' + $(if ($Camera) { " --camera $Camera" } else { '' }) +
               $(if ($Config) { " --config `$d/$Config" } else { '' })
        if ($Config -and -not (Test-Path -LiteralPath (Join-Path $car $Config))) {
            throw "Khong co file cau hinh thu nghiem: car\$Config"
        }
    }
    Write-Host 'Khoi dong tren Jetson. Mo duong link "Bang dieu khien" in ben duoi. Ctrl+C de dung xe va thoat.'
    & ssh.exe -tt -o ConnectTimeout=6 $destination ($install + $run)
    if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne 130) {
        throw "Phien tren Jetson ket thuc voi ma loi $LASTEXITCODE."
    }
} finally {
    if (Test-Path -LiteralPath $archive) { Remove-Item -LiteralPath $archive }
}
