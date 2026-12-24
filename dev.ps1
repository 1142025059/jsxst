# jsxst 本地服务管理：.\dev.ps1 start | stop | status | restart
# 服务地址：http://127.0.0.1:8001
# 进程：API（uvicorn，端口 8001）+ 后台解析 Worker（python -m app.worker）
# 日志写入 service\data\uvicorn*.log / worker*.log
param([string]$Action = "status")

$Port = 8001
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$DataDir = Join-Path $Root "service\data"
$WorkerPidFile = Join-Path $DataDir "worker.pid"
New-Item -ItemType Directory -Force -Path $DataDir | Out-Null

function Get-PythonExe {
    if ($env:JSXST_PYTHON -and (Test-Path -LiteralPath $env:JSXST_PYTHON)) {
        return $env:JSXST_PYTHON
    }
    $candidates = @(
        (Join-Path $Root ".venv\Scripts\python.exe"),
        (Join-Path $Root "service\.venv\Scripts\python.exe")
    )
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath $c) {
            return (Resolve-Path -LiteralPath $c).Path
        }
    }
    return "python"
}

function Get-ServerPid([int]$Port) {
    $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($conn) { return $conn.OwningProcess }
    return $null
}

function Get-WorkerProcesses {
    $list = @()
    foreach ($p in (Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue)) {
        $cmd = $p.CommandLine
        if ($cmd -and $cmd -like '*-m app.worker*') {
            $list += $p
        }
    }
    return $list
}

function Get-WorkerPid {
    $procs = @(Get-WorkerProcesses)
    if ($procs.Count -gt 0) { return [int]$procs[0].ProcessId }
    if (Test-Path -LiteralPath $WorkerPidFile) {
        $raw = (Get-Content -LiteralPath $WorkerPidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($raw -match '^\d+$') {
            $p = Get-Process -Id ([int]$raw) -ErrorAction SilentlyContinue
            if ($p) { return [int]$raw }
        }
        Remove-Item -LiteralPath $WorkerPidFile -Force -ErrorAction SilentlyContinue
    }
    return $null
}

function Clear-ProxyEnv {
    # 清掉进程里的代理环境变量再启动服务，避免 Windows 大小写变体导致 Start-Process 失败。
    foreach ($name in @('HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy',
                        'ALL_PROXY', 'all_proxy')) {
        for ($i = 0; $i -lt 4; $i++) {
            $cur = [System.Environment]::GetEnvironmentVariable($name, 'Process')
            if ([string]::IsNullOrEmpty($cur)) { break }
            [System.Environment]::SetEnvironmentVariable($name, $null, 'Process')
        }
    }
}

function Start-Worker($python) {
    $existing = Get-WorkerPid
    if ($existing) {
        Write-Host "jsxst Worker 已在运行 (PID $existing)，无需重复启动"
        return
    }
    $serviceDir = Join-Path $Root "service"
    $proc = Start-Process -FilePath $python `
        -ArgumentList @('-m', 'app.worker') `
        -WorkingDirectory $serviceDir -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $DataDir "worker.log") `
        -RedirectStandardError (Join-Path $DataDir "worker.err.log") `
        -PassThru
    Set-Content -LiteralPath $WorkerPidFile -Value $proc.Id -Encoding ascii
    Start-Sleep -Milliseconds 800
    if (-not $proc.HasExited) {
        Write-Host "jsxst Worker 已启动 (PID $($proc.Id))，日志: service\data\worker.log"
    } else {
        Remove-Item -LiteralPath $WorkerPidFile -Force -ErrorAction SilentlyContinue
        Write-Host "jsxst Worker 启动失败，查看 service\data\worker.err.log"
    }
}

function Start-Jsxst {
    $python = Get-PythonExe
    if (-not (Test-Path -LiteralPath $python) -and $python -ne "python") {
        Write-Host "未找到 Python: $python"
        return
    }
    Clear-ProxyEnv
    $existing = Get-ServerPid $Port
    if ($existing) {
        Write-Host "jsxst API 已在运行 (PID $existing，端口 $Port)，无需重复启动"
    } else {
        Start-Process -FilePath $python `
            -ArgumentList @('-m', 'uvicorn', 'app.main:app', '--app-dir', 'service',
                            '--host', '127.0.0.1', '--port', "$Port") `
            -WorkingDirectory $Root -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $DataDir "uvicorn.log") `
            -RedirectStandardError (Join-Path $DataDir "uvicorn.err.log") | Out-Null
        $pid2 = $null
        foreach ($i in 1..20) {
            Start-Sleep -Milliseconds 600
            $pid2 = Get-ServerPid $Port
            if ($pid2) { break }
        }
        if ($pid2) { Write-Host "jsxst API 已启动 (PID $pid2)，端口 $Port，日志: service\data\uvicorn.log" }
        else {
            Write-Host "jsxst API 启动失败，查看 service\data\uvicorn.err.log"
            return
        }
    }
    Start-Worker $python
}

function Stop-Jsxst {
    # 停止本项目启动的 API 与 Worker，不影响 notebook 等其他服务。
    $candProcs = @()
    foreach ($p in (Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue)) {
        $cmd = $p.CommandLine
        if (-not $cmd) { continue }
        if ($cmd -like '*-m uvicorn*' -and $cmd -like '*app.main:app*' -and $cmd -like "*--port*$Port*") {
            $candProcs += $p
        }
    }
    $roots = @()
    foreach ($p in $candProcs) {
        $parentId = $p.ParentProcessId
        $isChild = $candProcs | Where-Object { $_.ProcessId -eq $parentId }
        if (-not $isChild) { $roots += $p.ProcessId }
    }
    if (-not $roots) {
        $connPid = Get-ServerPid $Port
        if ($connPid) { $roots = @($connPid) }
    }
    foreach ($r in $roots) { taskkill /F /T /PID $r 2>$null | Out-Null }

    $workerPids = @(Get-WorkerProcesses | ForEach-Object { $_.ProcessId })
    foreach ($wp in $workerPids) { taskkill /F /T /PID $wp 2>$null | Out-Null }
    Remove-Item -LiteralPath $WorkerPidFile -Force -ErrorAction SilentlyContinue

    if (-not $roots -and $workerPids.Count -eq 0) {
        Write-Host "jsxst 未在运行（端口 $Port）"
        return
    }
    $parts = @()
    if ($roots) { $parts += "API: $($roots -join ', ')" }
    if ($workerPids.Count) { $parts += "Worker: $($workerPids -join ', ')" }
    Write-Host "jsxst 已停止（$($parts -join '；')）"
    $global:LASTEXITCODE = 0
}

function Show-Status {
    $p = Get-ServerPid $Port
    if ($p) {
        $proc = Get-Process -Id $p -ErrorAction SilentlyContinue
        $mem = if ($proc) { [math]::Round($proc.WorkingSet64 / 1MB) } else { '?' }
        Write-Host "jsxst API 运行中: PID $p，端口 $Port，内存 ${mem} MB，日志 service\data\uvicorn.log"
        try {
            $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/health" -TimeoutSec 3
            Write-Host "健康检查: ok=$($h.ok) strategies=$($h.strategies -join ', ') profile=$($h.profile)"
            if ($h.backends) { Write-Host "后端: db=$($h.backends.db) queue=$($h.backends.queue) blob=$($h.backends.blob)" }
        } catch {
            Write-Host "健康检查失败（API 可能仍在启动）: $($_.Exception.Message)"
        }
    } else {
        Write-Host "jsxst API 未在运行（端口 $Port）"
    }
    $wp = Get-WorkerPid
    if ($wp) {
        $wproc = Get-Process -Id $wp -ErrorAction SilentlyContinue
        $wmem = if ($wproc) { [math]::Round($wproc.WorkingSet64 / 1MB) } else { '?' }
        Write-Host "jsxst Worker 运行中: PID $wp，内存 ${wmem} MB，日志 service\data\worker.log"
    } else {
        Write-Host "jsxst Worker 未在运行"
    }
}

switch ($Action.ToLower()) {
    "start" { Start-Jsxst }
    "stop" { Stop-Jsxst }
    "status" { Show-Status }
    "restart" { Stop-Jsxst; Start-Sleep -Seconds 1; Start-Jsxst }
    default { Write-Host "用法: .\dev.ps1 start|stop|status|restart" }
}