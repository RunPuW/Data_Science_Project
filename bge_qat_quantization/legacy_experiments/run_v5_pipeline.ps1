$OutputEncoding = [Console]::OutputEncoding = [Text.Encoding]::UTF8

$modelDir = "F:\models\bge\bge-base-en-v1.5"
$v5Anchor1000Dir = "F:\models\bge\bge-base-en-v1.5-qat-v5-layer-1000"
$v5Anchor3000Dir = "F:\models\bge\bge-base-en-v1.5-qat-v5-layer-3000"
$v5Anchor5000Dir = "F:\models\bge\bge-base-en-v1.5-qat-v5-layer-5000"

Write-Host ">>> Starting Step 1: v5-layer-1000" -ForegroundColor Cyan
python qat_bge_v5.py --model-dir $modelDir --output-dir $v5Anchor1000Dir --max-steps 1000 --eval-every 250 --observer-freeze-step 500

if ($LASTEXITCODE -ne 0) {
    Write-Host "v5-layer-1000 failed." -ForegroundColor Red
    exit $LASTEXITCODE
}

$logFile = "$v5Anchor1000Dir\mini_g7_log.txt"
if (-not (Test-Path $logFile)) {
    Write-Host "Cannot find mini_g7_log.txt" -ForegroundColor Red
    exit 1
}

$lastLine = Get-Content $logFile | Select-Object -Last 1
Write-Host "Final evaluation: $lastLine" -ForegroundColor Yellow

$match = [regex]::Match($lastLine, 'cosine=([0-9.]+)')
if (-not $match.Success) {
    Write-Host "Failed to parse cosine." -ForegroundColor Red
    exit 1
}

$cosineStr = $match.Groups[1].Value
$cosine = [double]$cosineStr

Write-Host "Parsed Cosine: $cosine" -ForegroundColor Green

if ($cosine -lt 0.975) {
    Write-Host "Cosine < 0.975. FAILURE. The layer-wise distillation could not break the quantization bottleneck. Stopping for root cause analysis." -ForegroundColor Red
    exit 1
}
elseif ($cosine -ge 0.975 -and $cosine -lt 0.982) {
    Write-Host "0.975 <= Cosine < 0.982. Moderate improvement. Launching v5-layer-5000 by resuming from step 1000..." -ForegroundColor Cyan
    Remove-Item -Path $v5Anchor5000Dir -Recurse -Force -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force -Path $v5Anchor5000Dir | Out-Null
    Copy-Item -Path "$v5Anchor1000Dir\*" -Destination $v5Anchor5000Dir -Recurse -Force
    python qat_bge_v5.py --model-dir $modelDir --output-dir $v5Anchor5000Dir --max-steps 5000 --eval-every 250 --observer-freeze-step 500 --resume-from-checkpoint $v5Anchor5000Dir
}
elseif ($cosine -ge 0.982) {
    Write-Host "Cosine >= 0.982. Excellent improvement. Launching v5-layer-3000 by resuming from step 1000..." -ForegroundColor Cyan
    Remove-Item -Path $v5Anchor3000Dir -Recurse -Force -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force -Path $v5Anchor3000Dir | Out-Null
    Copy-Item -Path "$v5Anchor1000Dir\*" -Destination $v5Anchor3000Dir -Recurse -Force
    python qat_bge_v5.py --model-dir $modelDir --output-dir $v5Anchor3000Dir --max-steps 3000 --eval-every 250 --observer-freeze-step 500 --resume-from-checkpoint $v5Anchor3000Dir
}
