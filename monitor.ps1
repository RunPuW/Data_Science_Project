while($true) {
    $ts = Get-Date -Format "HH:mm:ss"
    Write-Host "`n=== [$ts] Monitor Cycle ===" -ForegroundColor Cyan

    # Test encode_benchmark
    try {
        $enc = Invoke-RestMethod -Uri http://localhost:8000/api/encode_benchmark -Method POST -ContentType "application/json" -Body '{"question":"Who invented the telephone?","rounds":3}' -TimeoutSec 120
        Write-Host "[ENCODE] L12=$($enc.base_bge.p50_ms)ms | L12_INT8=$($enc.base_bge_int8.p50_ms)ms | L10=$($enc.multi_exit.p50_ms)ms | speedup=$($enc.multi_exit.speedup)x" -ForegroundColor Green
    } catch {
        Write-Host "[ENCODE] ERROR: $_" -ForegroundColor Red
    }

    # Test each model
    foreach($m in @("base_bge","base_bge_int8","multi_exit")) {
        try {
            $r = Invoke-RestMethod -Uri http://localhost:8000/api/query -Method POST -ContentType "application/json" -Body (@{question="Who wrote Romeo and Juliet?";model=$m;llm="gpt-4o-mini";retriever="milvus_bge";top_k=3;max_tokens=32}|ConvertTo-Json) -TimeoutSec 60
            Write-Host "[$m] retrieval=$($r.timing.retrieval_ms)ms | generate=$($r.timing.generate_ms)ms | total=$($r.timing.total_ms)ms | gate=$($r.gate_decision) score=$($r.top1_score)" -ForegroundColor Yellow
        } catch {
            Write-Host "[$m] ERROR: $_" -ForegroundColor Red
        }
    }

    Write-Host "--- cycle complete, waiting 30s ---" -ForegroundColor DarkGray
    Start-Sleep -Seconds 30
}
