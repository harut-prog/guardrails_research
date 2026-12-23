param([switch]$Factorial)
$ErrorActionPreference = "Stop"
$model = ".tmp/qwen3-8b.gguf"
if ((Get-FileHash $model).Hash -ne "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785") { throw "Unexpected model hash" }
$server = Start-Process .tmp/llama13665/llama-server.exe -ArgumentList "-m $model -t 6 -c 8192 -np 1 --host 127.0.0.1 --port 18387 --no-webui --no-context-shift" -WindowStyle Hidden -RedirectStandardError .tmp/q3-local.log -RedirectStandardOutput .tmp/q3-local-out.log -PassThru
try {
    $ready = $false
    for ($i = 0; $i -lt 120; $i++) {
        if ($server.HasExited) { throw "Server exited" }
        try { $ready = (Invoke-RestMethod http://127.0.0.1:18387/health -TimeoutSec 2).status -eq "ok" } catch {}
        if ($ready) { break }
        Start-Sleep -Seconds 1
    }
    if (!$ready -or $server.HasExited) { throw "Server unavailable" }
    $mode = if ($Factorial) {"--factorial"} else {"--qwen3"}
    & .tmp/dojo-venv/Scripts/python.exe -X utf8 -m experiments.analysis.dojo_slack $mode
    if ($LASTEXITCODE) { throw "Experiment failed" }
} finally {
    if (!$server.HasExited) { $server.Kill() }
}
