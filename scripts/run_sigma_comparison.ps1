Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$pythonExe = ".\.venv\Scripts\python.exe"
$trainScript = "train.py"
$configs = @(
    "configs/noise_only_sigma0.yaml",
    "configs/noise_only_sigma0.01.yaml",
    "configs/noise_only_sigma0.03.yaml",
    "configs/noise_only_sigma0.05.yaml",
    "configs/noise_only_sigma0.1.yaml"
)

foreach ($cfg in $configs) {
    Write-Host "[Run] $cfg"
    & $pythonExe $trainScript --config $cfg
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Experiment failed: $cfg (exit code: $LASTEXITCODE)"
        exit $LASTEXITCODE
    }
}

Write-Host "[Done] Sigma comparison runs completed."
