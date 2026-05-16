$OutputEncoding = [Console]::OutputEncoding = [Text.Encoding]::UTF8

$modelDir = "F:\models\bge\bge-base-en-v1.5"
$v4Anchor1000Dir = "F:\models\bge\bge-base-en-v1.5-qat-v4-anchor-1000"
$v4Anchor3000Dir = "F:\models\bge\bge-base-en-v1.5-qat-v4-anchor-3000"
$v4LowNceDir = "F:\models\bge\bge-base-en-v1.5-qat-v4-low-nce"

Write-Host ">>> Starting Step 1: v4-anchor-1000" -ForegroundColor Cyan
python qat_bge_v4.py --model-dir $modelDir --output-dir $v4Anchor1000Dir --max-steps 1000 --eval-every 250 --observer-freeze-step 500

if ($LASTEXITCODE -ne 0) {
    Write-Host "v4-anchor-1000 failed." -ForegroundColor Red
    exit $LASTEXITCODE
}

# Parse final cosine from mini_g7_log.txt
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

if ($cosine -lt 0.970) {
    Write-Host "Cosine < 0.970. Stopping for root cause analysis." -ForegroundColor Red
    exit 1
}
elseif ($cosine -ge 0.970 -and $cosine -lt 0.980) {
    Write-Host "0.970 <= Cosine < 0.980. Launching v4-anchor-low-nce (1000 steps)..." -ForegroundColor Cyan
    # Notice we start low nce fresh or resume? User said: "立即切 v4-anchor-low-nce（不等 3000 步）". 
    # Usually it means starting a new branch, but since the plan implies changing hyperparams, it could be a fresh start or resume.
    # To be safe, we start a new run or resume? "隔离 NCE 对漂移的贡献", maybe resume?
    # I will just start it fresh with max_steps 1000, lambda_nce=0.25 as requested in the plan: 
    # "Launch v4-anchor-low-nce (1000 steps, nce weight = 0.25)."
    python qat_bge_v4.py --model-dir $modelDir --output-dir $v4LowNceDir --max-steps 1000 --eval-every 250 --observer-freeze-step 500 --lambda-nce 0.25
}
elseif ($cosine -ge 0.980) {
    Write-Host "Cosine >= 0.980. Launching v4-anchor-3000 by resuming from step 1000..." -ForegroundColor Cyan
    # Copy checkpoint from 1000 to 3000 directory to avoid overwriting the 1000 checkpoint log
    Copy-Item -Path "$v4Anchor1000Dir\*" -Destination $v4Anchor3000Dir -Recurse -Force
    python qat_bge_v4.py --model-dir $modelDir --output-dir $v4Anchor3000Dir --max-steps 3000 --eval-every 250 --observer-freeze-step 500 --resume-from-checkpoint $v4Anchor3000Dir
}
