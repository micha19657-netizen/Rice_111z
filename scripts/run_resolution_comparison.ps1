Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$pythonExe = ".\.venv\Scripts\python.exe"
$trainScript = "train.py"
$configs = @(
    "configs/baseline_res224.yaml",
    "configs/baseline_res256.yaml",
    "configs/baseline_res384.yaml",
    "configs/baseline_res512.yaml"
)

foreach ($cfg in $configs) {
    Write-Host "[Run] $cfg"
    & $pythonExe $trainScript --config $cfg
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Experiment failed: $cfg (exit code: $LASTEXITCODE)"
        exit $LASTEXITCODE
    }
}

Write-Host "[Done] Resolution comparison runs completed."
