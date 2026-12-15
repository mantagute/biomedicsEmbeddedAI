# Fluxo Vitis HLS 2024.2 no Windows (csim -> csynth -> IP) para a Zybo Z7-20.
#   powershell -File scripts\run_hls_win.ps1            (a partir de emg_loso_regression)
#   powershell -File scripts\run_hls_win.ps1 -Models ridge_temporal -SkipCsim
param(
    [string[]]$Models = @("biomlp_temporal", "ridge_temporal"),
    [string]$Settings = "C:\Xilinx\Vitis_HLS\2024.2\settings64.bat",
    [switch]$SkipCsim
)
foreach ($m in $Models) {
    $cfg = "hls\$m.cfg"
    $work = "hls\hls_build\$m"
    Write-Host "=== $m ==="
    if (-not $SkipCsim) {
        cmd /c "$Settings && vitis-run --mode hls --csim --config $cfg --work_dir $work"
        if ($LASTEXITCODE -ne 0) { Write-Host "csim falhou em $m"; continue }
    }
    cmd /c "$Settings && vitis-run --mode hls --syn --config $cfg --work_dir $work"
    if ($LASTEXITCODE -ne 0) { Write-Host "csynth falhou em $m"; continue }
    cmd /c "$Settings && vitis-run --mode hls --package --config $cfg --work_dir $work"
}
