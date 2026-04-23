Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$pythonExe = ".\.venv\Scripts\python.exe"
$trainScript = "train.py"
$configs = @(
    "configs/noise_only_sigma0.001.yaml",
    "configs/noise_only_sigma0.003.yaml",
    "configs/noise_only_sigma0.005.yaml",
    "configs/noise_only_sigma0.008.yaml"
)

foreach ($cfg in $configs) {
    Write-Host "[Run] $cfg"
    & $pythonExe $trainScript --config $cfg
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Experiment failed: $cfg (exit code: $LASTEXITCODE)"
        exit $LASTEXITCODE
    }
}

Write-Host "[Done] Small sigma comparison runs completed."
