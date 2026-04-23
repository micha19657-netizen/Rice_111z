Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$pythonExe = ".\.venv\Scripts\python.exe"
$trainScript = "train.py"
$configs = @(
    "configs/noise_consistency_lambda0.yaml",
    "configs/noise_consistency_lambda0.01.yaml",
    "configs/noise_consistency_lambda0.05.yaml",
    "configs/noise_consistency_lambda0.1.yaml",
    "configs/noise_consistency_lambda0.3.yaml"
)

foreach ($cfg in $configs) {
    Write-Host "[Run] $cfg"
    & $pythonExe $trainScript --config $cfg
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Experiment failed: $cfg (exit code: $LASTEXITCODE)"
        exit $LASTEXITCODE
    }
}

Write-Host "[Done] Lambda comparison runs completed."
