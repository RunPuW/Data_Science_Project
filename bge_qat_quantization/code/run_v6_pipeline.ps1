$OutputEncoding = [Console]::OutputEncoding = [Text.Encoding]::UTF8

$modelDir = "F:\models\bge\bge-base-en-v1.5"
$v6Anchor1000Dir = "F:\models\bge\bge-base-en-v1.5-qat-v6-mixed-1000"
$v6Anchor3000Dir = "F:\models\bge\bge-base-en-v1.5-qat-v6-mixed-3000"
$v6Anchor5000Dir = "F:\models\bge\bge-base-en-v1.5-qat-v6-mixed-5000"

Write-Host ">>> Starting Step 1: v6-mixed-1000" -ForegroundColor Cyan
python qat_bge_v6.py --model-dir $modelDir --output-dir $v6Anchor1000Dir --max-steps 1000 --eval-every 250 --observer-freeze-step 500

if ($LASTEXITCODE -ne 0) {
    Write-Host "v6-mixed-1000 failed." -ForegroundColor Red
    exit $LASTEXITCODE
}

$logFile = "$v6Anchor1000Dir\mini_g7_log.txt"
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

if ($cosine -lt 0.980) {
    Write-Host "Cosine < 0.980. FAILURE. Model degraded below the static baseline of 0.981. Stopping for analysis." -ForegroundColor Red
    exit 1
}
elseif ($cosine -ge 0.980 -and $cosine -lt 0.984) {
    Write-Host "0.980 <= Cosine < 0.984. Launching v6-mixed-5000 by resuming from step 1000..." -ForegroundColor Cyan
    Remove-Item -Path $v6Anchor5000Dir -Recurse -Force -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force -Path $v6Anchor5000Dir | Out-Null
    Copy-Item -Path "$v6Anchor1000Dir\*" -Destination $v6Anchor5000Dir -Recurse -Force
    python qat_bge_v6.py --model-dir $modelDir --output-dir $v6Anchor5000Dir --max-steps 5000 --eval-every 250 --observer-freeze-step 500 --resume-from-checkpoint $v6Anchor5000Dir
}
elseif ($cosine -ge 0.984) {
    Write-Host "Cosine >= 0.984. Excellent! Launching v6-mixed-3000 by resuming from step 1000..." -ForegroundColor Cyan
    Remove-Item -Path $v6Anchor3000Dir -Recurse -Force -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force -Path $v6Anchor3000Dir | Out-Null
    Copy-Item -Path "$v6Anchor1000Dir\*" -Destination $v6Anchor3000Dir -Recurse -Force
    python qat_bge_v6.py --model-dir $modelDir --output-dir $v6Anchor3000Dir --max-steps 3000 --eval-every 250 --observer-freeze-step 500 --resume-from-checkpoint $v6Anchor3000Dir
}
