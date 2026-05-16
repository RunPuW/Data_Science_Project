$models = @("deepseek-v3.2", "kimi-k2.5", "o4-mini", "gpt-5.2")
foreach ($model in $models) {
    Write-Host "Starting $model at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    python experiments/run_paper_experiment.py --dataset nq_open --n 200 --top_k 5 --llm $model
    Write-Host "Finished $model at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
}
Write-Host "All done. Run: python scripts/llm_ablation_summary.py"
