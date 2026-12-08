$pythonRuntime = Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
if (-not (Test-Path -LiteralPath $pythonRuntime)) {
    $pythonRuntime = (Get-Command python -ErrorAction Stop).Source
}

if ($args -notcontains '--dry-run' -and $args -notcontains '--url') {
    $modelDirectory = Join-Path (Split-Path $PSScriptRoot -Parent) 'OllamaModels'
    if (-not $env:OLLAMA_MODELS -and (Test-Path -LiteralPath $modelDirectory)) {
        $env:OLLAMA_MODELS = $modelDirectory
    }
    $serverReady = $false
    try {
        $null = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2
        $serverReady = $true
    } catch {}
    if (-not $serverReady) {
        $ollama = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'
        if (-not (Test-Path -LiteralPath $ollama)) {
            throw "Ollama is not installed at $ollama. Start your existing Ollama app, then retry."
        }
        Start-Process -FilePath $ollama -ArgumentList 'serve' -WindowStyle Hidden | Out-Null
        for ($attempt = 0; $attempt -lt 30; $attempt++) {
            Start-Sleep -Seconds 1
            try {
                $null = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2
                $serverReady = $true
                break
            } catch {}
        }
        if (-not $serverReady) {
            throw 'Ollama did not become ready on http://127.0.0.1:11434.'
        }
    }
}

& $pythonRuntime (Join-Path $PSScriptRoot 'run_dyadic_contests.py') @args
exit $LASTEXITCODE
