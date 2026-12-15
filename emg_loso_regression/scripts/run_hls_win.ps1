# Fluxo Vitis HLS 2024.2 no Windows (csim -> csynth + IP) para a Zybo Z7-20.
#   powershell -ExecutionPolicy Bypass -File scripts\run_hls_win.ps1   (a partir de emg_loso_regression)
#   ... -Models ridge_temporal -SkipCsim
# Obs.: no 2024.2 a sintese e feita pelo v++ -c; como o .cfg define
# package.output.format=ip_catalog, o v++ -c ja exporta o IP (.zip).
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
    cmd /c "$Settings && v++ -c --mode hls --config $cfg --work_dir $work"
    if ($LASTEXITCODE -ne 0) { Write-Host "csynth falhou em $m"; continue }
    Write-Host "IP: $work\hls\impl\ip\"
}
