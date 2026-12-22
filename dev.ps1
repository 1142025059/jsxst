# jsxst 本地服务管理：.\dev.ps1 start | stop | status | restart
# 服务地址：http://127.0.0.1:8001
# 日志写入 service\data\uvicorn*.log
param([string]$Action = "status")

$Port = 8001
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$DataDir = Join-Path $Root "service\data"
New-Item -ItemType Directory -Force -Path $DataDir | Out-Null

function Get-PythonExe {
    if ($env:JSXST_PYTHON -and (Test-Path -LiteralPath $env:JSXST_PYTHON)) {
        return $env:JSXST_PYTHON
    }
    $candidates = @(
        (Join-Path $Root ".venv\Scripts\python.exe"),
        (Join-Path $Root "service\.venv\Scripts\python.exe"),
        (Join-Path $Root "..\..\interview\a1_ocr\.venv\Scripts\python.exe")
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

function Start-Jsxst {
    $existing = Get-ServerPid $Port
    if ($existing) {
        Write-Host "jsxst 已在运行 (PID $existing，端口 $Port)，无需重复启动"
        return
    }
    $python = Get-PythonExe
    if (-not (Test-Path -LiteralPath $python) -and $python -ne "python") {
        Write-Host "未找到 Python: $python"
        return
    }
    Clear-ProxyEnv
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
    if ($pid2) { Write-Host "jsxst 已启动 (PID $pid2)，端口 $Port，日志: service\data\uvicorn.log" }
    else { Write-Host "jsxst 启动失败，查看 service\data\uvicorn.err.log" }
}

function Stop-Jsxst {
    # 只停止本项目启动的 uvicorn（--port 8001），不影响 notebook 等其他服务。
    $candProcs = @()
    foreach ($p in (Get-CimInstance Win32_Process -Filter "Name='python.exe'")) {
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
        if ($connPid) { $roots = @($connPid) } else { Write-Host "jsxst 未在运行（端口 $Port）"; return }
    }
    foreach ($r in $roots) { taskkill /F /T /PID $r | Out-Null }
    Write-Host "jsxst 已停止（端口 $Port，进程: $($roots -join ', ')）"
}

function Show-Status {
    $p = Get-ServerPid $Port
    if ($p) {
        $proc = Get-Process -Id $p -ErrorAction SilentlyContinue
        $mem = if ($proc) { [math]::Round($proc.WorkingSet64 / 1MB) } else { '?' }
        Write-Host "jsxst 运行中: PID $p，端口 $Port，内存 ${mem} MB，日志 service\data\uvicorn.log"
        try {
            $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/health" -TimeoutSec 3
            Write-Host "健康检查: ok=$($h.ok) strategies=$($h.strategies -join ', ')"
        } catch {
            Write-Host "健康检查失败（服务可能仍在启动）: $($_.Exception.Message)"
        }
    } else {
        Write-Host "jsxst 未在运行（端口 $Port）"
    }
}

switch ($Action.ToLower()) {
    "start" { Start-Jsxst }
    "stop" { Stop-Jsxst }
    "status" { Show-Status }
    "restart" { Stop-Jsxst; Start-Sleep -Seconds 1; Start-Jsxst }
    default { Write-Host "用法: .\dev.ps1 start|stop|status|restart" }
}