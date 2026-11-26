# Copy the Waveshare ROS driver workspace from a working car to a new car and build it.
#   powershell -ExecutionPolicy Bypass -File laptop\copy_driver.ps1 -From 10.3.94.32 -To 10.3.78.227
param(
    [Parameter(Mandatory = $true)][string]$From,
    [Parameter(Mandatory = $true)][string]$To,
    [ValidatePattern('^[a-z_][a-z0-9_-]*$')]
    [string]$User = 'jetson'
)

$ErrorActionPreference = 'Stop'
foreach ($ip in @($From, $To)) {
    $a = $null
    if (-not [System.Net.IPAddress]::TryParse($ip, [ref]$a)) { throw "Dia chi IP khong hop le: $ip" }
}
$local = Join-Path ([System.IO.Path]::GetTempPath()) 'jnc-driver.tgz'

# 1. On the working car: find the workspace that holds the "jetracer" package and pack its src.
$pack = 'source /opt/ros/melodic/setup.bash; p=; for s in ~/jetracer_ws ~/catkin_ws ~/*_ws ~/*/*_ws; do ' +
        '[ -r $s/devel/setup.bash ] || continue; p=$(source $s/devel/setup.bash && rospack find jetracer 2>/dev/null) && ws=$s && break; done; ' +
        'if [ -z $p ]; then echo Xe nguon cung khong co goi jetracer.; exit 4; fi; ' +
        'echo Driver tren xe nguon: $p - workspace $ws; ' +
        'tar -czf /tmp/jnc-driver.tgz -C $ws/src --exclude=.git . && ls -la /tmp/jnc-driver.tgz'
Write-Host "1/4  Dong goi driver tren xe $From (nhap mat khau xe $From)."
& ssh.exe -o ConnectTimeout=6 "$User@$From" $pack
if ($LASTEXITCODE -ne 0) { throw "Khong dong goi duoc driver tren xe $From." }

Write-Host "2/4  Tai ve laptop (nhap mat khau xe $From)."
& scp.exe -o ConnectTimeout=6 "${User}@${From}:/tmp/jnc-driver.tgz" $local
if ($LASTEXITCODE -ne 0) { throw 'Khong tai duoc file driver.' }

Write-Host "3/4  Gui sang xe $To (nhap mat khau xe $To)."
& scp.exe -o ConnectTimeout=6 $local "${User}@${To}:/tmp/jnc-driver.tgz"
if ($LASTEXITCODE -ne 0) { throw "Khong gui duoc sang xe $To." }

# 2. On the new car: unpack into ~/catkin_ws/src (keeping a backup) and build only the driver.
$build = 'set -e; source /opt/ros/melodic/setup.bash; ws=~/catkin_ws; mkdir -p $ws/src; ' +
         'if ls -A $ws/src | grep -qv CMakeLists.txt; then cp -a $ws/src $ws/src.backup.$(date +%s); fi; ' +
         'tar -xzf /tmp/jnc-driver.tgz -C $ws/src; rm -f /tmp/jnc-driver.tgz; cd $ws; ' +
         'echo Build goi jetracer, mat vai phut...; catkin_make --only-pkg-with-deps jetracer -j2; ' +
         'source $ws/devel/setup.bash; echo Da cai: $(rospack find jetracer)'
Write-Host "4/4  Cai va build tren xe $To (nhap mat khau xe $To). Mat vai phut."
& ssh.exe -tt -o ConnectTimeout=6 "$User@$To" $build
if ($LASTEXITCODE -ne 0) { throw "Build driver tren xe $To that bai. Gui noi dung o tren cho Claude." }
Remove-Item -LiteralPath $local -ErrorAction SilentlyContinue
Write-Host "Xong. Chay xe $To bang deploy.ps1 -Jetson $To -Camera csi"
