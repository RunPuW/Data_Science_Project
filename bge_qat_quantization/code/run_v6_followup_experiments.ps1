param(
    [int]$TimeBudgetMinutes = 60,
    [switch]$EstimateOnly,
    [switch]$SkipEncoding,
    [switch]$SkipQuality
)

$ErrorActionPreference = "Stop"
$OutputEncoding = [Console]::OutputEncoding = [Text.Encoding]::UTF8

$Python = "D:\Anaconda2025\envs\ESE\python.exe"
$Root = "F:\bge_qat"
$Cache = "F:\bge_qat\eval_cache"
$LogDir = Join-Path $Cache "v6_followup_logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

# Some Conda/Windows sessions contain both PATH and Path. Start-Process builds
# a case-insensitive environment dictionary and fails if both are present.
$pathValue = $env:PATH
[Environment]::SetEnvironmentVariable("Path", $null, "Process")
[Environment]::SetEnvironmentVariable("PATH", $pathValue, "Process")

$encodingJson = Join-Path $Cache "int8_benchmark_v6_trt_fixed.json"
$encodingMd = Join-Path $Cache "int8_benchmark_v6_trt_fixed.md"
$qualityJson = Join-Path $Cache "v6_256d_quality_report.json"
$qualityMd = Join-Path $Cache "v6_256d_quality_report.md"

function Test-HasFiles($Path) {
    return (Test-Path $Path) -and ((Get-ChildItem -Path $Path -File -ErrorAction SilentlyContinue | Measure-Object).Count -gt 0)
}

function Invoke-WithTimeout {
    param(
        [string]$Name,
        [string[]]$ArgumentList,
        [int]$TimeoutSeconds,
        [string]$StdoutPath,
        [string]$StderrPath
    )

    Write-Host ">>> Running $Name with timeout ${TimeoutSeconds}s" -ForegroundColor Cyan
    $proc = Start-Process -FilePath $Python `
        -ArgumentList $ArgumentList `
        -WorkingDirectory $Root `
        -RedirectStandardOutput $StdoutPath `
        -RedirectStandardError $StderrPath `
        -WindowStyle Hidden `
        -PassThru

    $finished = $proc.WaitForExit($TimeoutSeconds * 1000)
    if (-not $finished) {
        Write-Host ">>> $Name exceeded timeout; stopping process $($proc.Id)" -ForegroundColor Red
        Stop-Process -Id $proc.Id -Force
        throw "$Name exceeded timeout ${TimeoutSeconds}s"
    }
    if ($proc.ExitCode -ne 0) {
        throw "$Name failed with exit code $($proc.ExitCode). See $StdoutPath and $StderrPath"
    }
}

# Conservative runtime estimate.
# Encoding benchmark may need to build one TensorRT INT8 engine. Retrieval quality
# reuses existing embeddings/indexes and refuses multi-hour HNSW builds.
$hasBaseEngine = Test-HasFiles (Join-Path $Cache "trt_engines_v6\base_fp16")
$hasInt8Engine = Test-HasFiles (Join-Path $Cache "trt_engines_v6\v6_int8")
$encodingEstimateSeconds = if ($hasBaseEngine -and $hasInt8Engine) { 600 } elseif ($hasBaseEngine) { 1500 } else { 2400 }

Write-Host ">>> Estimating retrieval-quality runtime..." -ForegroundColor Cyan
& $Python (Join-Path $Root "eval_v6_256d_retrieval_quality.py") `
    --estimate-only `
    --time-budget-minutes $TimeBudgetMinutes `
    --output-json $qualityJson `
    --output-md $qualityMd
if ($LASTEXITCODE -ne 0) {
    throw "Retrieval estimate failed."
}

$qualityEstimate = (Get-Content $qualityJson -Raw | ConvertFrom-Json).runtime_estimate.total_seconds
$totalEstimate = 0.0
if (-not $SkipEncoding) {
    $totalEstimate += [double]$encodingEstimateSeconds
}
if (-not $SkipQuality) {
    $totalEstimate += [double]$qualityEstimate
}
$budgetSeconds = $TimeBudgetMinutes * 60

Write-Host ""
Write-Host "Estimated encoding benchmark: $(if ($SkipEncoding) { 'SKIPPED' } else { "$([math]::Round($encodingEstimateSeconds / 60, 1)) min" })"
Write-Host "Estimated retrieval quality:  $(if ($SkipQuality) { 'SKIPPED' } else { "$([math]::Round($qualityEstimate / 60, 1)) min" })"
Write-Host "Estimated total:              $([math]::Round($totalEstimate / 60, 1)) min"
Write-Host "Budget:                       $TimeBudgetMinutes min"

if ($totalEstimate -gt $budgetSeconds) {
    Write-Host ">>> Estimated runtime exceeds budget. Stopping before experiments." -ForegroundColor Red
    exit 2
}

if ($EstimateOnly) {
    Write-Host ">>> EstimateOnly set. Code and flow are ready; experiments not started." -ForegroundColor Yellow
    exit 0
}

$started = Get-Date
$deadline = $started.AddSeconds($budgetSeconds)

if (-not $SkipEncoding) {
    $remaining = [int]([math]::Max(60, ($deadline - (Get-Date)).TotalSeconds))
    Invoke-WithTimeout `
        -Name "12.1 fixed TensorRT encoding benchmark" `
        -TimeoutSeconds $remaining `
        -StdoutPath (Join-Path $LogDir "encoding_benchmark.stdout.log") `
        -StderrPath (Join-Path $LogDir "encoding_benchmark.stderr.log") `
        -ArgumentList @(
            (Join-Path $Root "benchmark_int8_encoding_v6.py"),
            "--seq-len", "128",
            "--output-json", $encodingJson,
            "--output-md", $encodingMd
        )
}

if (-not $SkipQuality) {
    $remaining = [int]([math]::Max(60, ($deadline - (Get-Date)).TotalSeconds))
    Invoke-WithTimeout `
        -Name "12.2 768d vs 256d retrieval quality" `
        -TimeoutSeconds $remaining `
        -StdoutPath (Join-Path $LogDir "retrieval_quality.stdout.log") `
        -StderrPath (Join-Path $LogDir "retrieval_quality.stderr.log") `
        -ArgumentList @(
            (Join-Path $Root "eval_v6_256d_retrieval_quality.py"),
            "--time-budget-minutes", ([math]::Floor($remaining / 60)).ToString(),
            "--output-json", $qualityJson,
            "--output-md", $qualityMd
        )
}

Write-Host ">>> Completed v6 follow-up experiments." -ForegroundColor Green
Write-Host "Encoding report: $encodingMd"
Write-Host "Quality report:  $qualityMd"
