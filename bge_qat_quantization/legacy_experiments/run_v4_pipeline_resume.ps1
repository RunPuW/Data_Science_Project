$OutputEncoding = [Console]::OutputEncoding = [Text.Encoding]::UTF8

$modelDir = "F:\models\bge\bge-base-en-v1.5"
$v4Anchor1000Dir = "F:\models\bge\bge-base-en-v1.5-qat-v4-anchor-1000"
$v4Anchor3000Dir = "F:\models\bge\bge-base-en-v1.5-qat-v4-anchor-3000"
$v4LowNceDir = "F:\models\bge\bge-base-en-v1.5-qat-v4-low-nce"

# We already ran v4-anchor-1000. Let's just parse the log.
$logFile = "$v4Anchor1000Dir\mini_g7_log.txt"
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

if ($cosine -lt 0.960) {
    Write-Host "Cosine < 0.960. FAILURE. Stopping for root cause analysis." -ForegroundColor Red
    exit 1
}
elseif ($cosine -ge 0.960 -and $cosine -lt 0.970) {
    Write-Host "0.960 <= Cosine < 0.970. Drift is high. Launching v4-anchor-low-nce by resuming..." -ForegroundColor Cyan
    Copy-Item -Path "$v4Anchor1000Dir\*" -Destination $v4LowNceDir -Recurse -Force
    python qat_bge_v4.py --model-dir $modelDir --output-dir $v4LowNceDir --max-steps 2000 --eval-every 250 --observer-freeze-step 500 --resume-from-checkpoint $v4LowNceDir --lambda-nce 0.25
}
elseif ($cosine -ge 0.970 -and $cosine -lt 0.980) {
    Write-Host "0.970 <= Cosine < 0.980. Normal. Launching v4-anchor-3000 by resuming from step 1000..." -ForegroundColor Cyan
    Copy-Item -Path "$v4Anchor1000Dir\*" -Destination $v4Anchor3000Dir -Recurse -Force
    python qat_bge_v4.py --model-dir $modelDir --output-dir $v4Anchor3000Dir --max-steps 3000 --eval-every 250 --observer-freeze-step 500 --resume-from-checkpoint $v4Anchor3000Dir
}
elseif ($cosine -ge 0.980) {
    Write-Host "Cosine >= 0.980. Success! Ready for full dataset run." -ForegroundColor Green
}
