param([string]$PythonExe = '')
$ErrorActionPreference = 'Stop'
$projectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$pythonFolder = Join-Path $projectRoot 'Python'
$logFolder = Join-Path $projectRoot 'offline_setup_logs'
New-Item -ItemType Directory -Path $logFolder -Force | Out-Null
$logFile = Join-Path $logFolder ('setup_' + (Get-Date -Format 'yyyyMMdd_HHmmss') + '.txt')
$transcribing = $false
$resultCode = 1

function Test-PythonRuntime([string]$Candidate) {
    if (-not $Candidate -or -not (Test-Path -LiteralPath $Candidate -PathType Leaf)) { return $null }
    if ($Candidate -match '\\WindowsApps\\') { return $null }
    try {
        $info = & $Candidate -I (Join-Path $PSScriptRoot 'probe_python.py') 2>$null
        if ($LASTEXITCODE -eq 0) { return ($info | ConvertFrom-Json) }
    } catch {}
    return $null
}

function Find-PythonRuntime {
    if ($PythonExe) {
        $runtime = Test-PythonRuntime $PythonExe
        if ($runtime) { return $runtime }
        throw '指定的Python不可用：需要Windows 64位完整版Python 3.11或3.12（含Tk）。'
    }
    $candidates = New-Object 'System.Collections.Generic.List[string]'
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($launcher) {
        foreach ($version in @('-3.12','-3.11')) {
            try {
                $found = & $launcher.Source $version -I -c 'import sys; print(sys.executable)' 2>$null
                if ($LASTEXITCODE -eq 0 -and $found) { $candidates.Add([string]$found) }
            } catch {}
        }
    }
    foreach ($registryRoot in @('HKCU:\Software\Python\PythonCore','HKLM:\Software\Python\PythonCore','HKLM:\Software\WOW6432Node\Python\PythonCore')) {
        if (Test-Path -LiteralPath $registryRoot) {
            foreach ($entry in Get-ChildItem -LiteralPath $registryRoot) {
                $installKey = Join-Path $entry.PSPath 'InstallPath'
                if (Test-Path -LiteralPath $installKey) {
                    $path = (Get-Item -LiteralPath $installKey).GetValue('')
                    if ($path) { $candidates.Add((Join-Path $path 'python.exe')) }
                }
            }
        }
    }
    $command = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($command) { $candidates.Add($command.Source) }
    $candidates.Add((Join-Path $pythonFolder '.venv\Scripts\python.exe'))
    foreach ($candidate in ($candidates | Select-Object -Unique)) {
        $runtime = Test-PythonRuntime $candidate
        if ($runtime) {
            # Use the full base interpreter, never relocate a virtual environment.
            $baseExe = Join-Path $runtime.base 'python.exe'
            $baseRuntime = Test-PythonRuntime $baseExe
            if ($baseRuntime) { return $baseRuntime }
        }
    }
    throw '未找到64位完整版Python 3.11/3.12。截图中的电脑已有Python；请把此日志提供给本地助手，或安装完整版Python后重试。不要从主机复制.venv。'
}

try {
    Start-Transcript -LiteralPath $logFile -Force | Out-Null
    $transcribing = $true
    Write-Host '脑电RC12统一平台：离线安装。无需互联网，不改变脑电固件和旧实验数据。'
    Write-Host ('工作目录：' + $projectRoot)
    $runtime = Find-PythonRuntime
    Write-Host ('已找到：' + $runtime.exe + ' / Python 3.' + $runtime.minor)
    $wheelFolder = Join-Path $PSScriptRoot ('win_amd64_cp3' + $runtime.minor)
    $commonFolder = Join-Path $PSScriptRoot 'common'
    $manifest = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'WHEEL_MANIFEST.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    $requirements = Join-Path $pythonFolder 'requirements-offline.txt'
    if ((Get-FileHash -LiteralPath $requirements -Algorithm SHA256).Hash.ToLowerInvariant() -ne $manifest.requirements_sha256) {
        throw '离线依赖清单损坏或混版，请重新完整解压。'
    }
    $selected = $manifest.variants.('cp3' + $runtime.minor)
    if (-not $selected) { throw '压缩包缺少当前Python版本的依赖清单。' }
    Write-Host '正在核对离线文件完整性……'
    foreach ($entry in $selected.PSObject.Properties) {
        $file = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot $entry.Name))
        if (-not $file.StartsWith($PSScriptRoot + [IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase)) { throw '离线清单路径异常。' }
        if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw ('缺少离线文件：' + $entry.Name) }
        if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.Value) { throw ('离线文件校验失败：' + $entry.Name) }
    }
    $venvFolder = [IO.Path]::GetFullPath((Join-Path $pythonFolder '.venv'))
    if (Test-Path -LiteralPath $venvFolder) {
        $existing = Get-Item -LiteralPath $venvFolder -Force
        if (($existing.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) { throw '.venv为链接目录，请先由本地助手检查，避免移动其他位置的环境。' }
        $backup = [IO.Path]::GetFullPath((Join-Path $pythonFolder ('.venv_before_offline_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))))
        foreach ($path in @($venvFolder,$backup)) {
            if (-not $path.StartsWith($pythonFolder + [IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase)) { throw '环境备份路径不在本工程内。' }
        }
        Write-Host ('保留已有环境为：' + [IO.Path]::GetFileName($backup))
        Move-Item -LiteralPath $venvFolder -Destination $backup
    }
    Write-Host '正在为这台电脑创建独立环境……'
    & $runtime.exe -I -m venv $venvFolder
    if ($LASTEXITCODE -ne 0) { throw '创建Python环境失败。' }
    $localPython = Join-Path $venvFolder 'Scripts\python.exe'
    Write-Host '正在从本地文件安装依赖，不连接任何下载网站……'
    & $localPython -I -m pip --isolated --disable-pip-version-check install --no-index --no-cache-dir --only-binary=:all: --find-links $wheelFolder --find-links $commonFolder -r $requirements
    if ($LASTEXITCODE -ne 0) { throw '离线依赖安装失败，请保留本日志。' }
    & $localPython -I -m pip --isolated --disable-pip-version-check check
    if ($LASTEXITCODE -ne 0) { throw '依赖一致性检查失败。' }
    $env:MPLCONFIGDIR = Join-Path $pythonFolder '.matplotlib_cache'
    Write-Host '正在检查启动文件、Tk界面库与科学计算依赖……'
    & $localPython -E -s (Join-Path $pythonFolder 'launch.py') --check
    if ($LASTEXITCODE -ne 0) { throw '主程序启动检查失败。' }
    & $localPython -I (Join-Path $PSScriptRoot 'check_gui.py')
    if ($LASTEXITCODE -ne 0) { throw '窗口环境检查失败。' }
    Write-Host '安装成功。连接脑电板热点后，运行 START_WINDOWS.bat 或“02_启动脑电平台.bat”。' -ForegroundColor Green
    Write-Host '所有正式任务从同一平台进入；到“6 插件”选择起步准备。旧起步准备快捷方式也回到此平台。'
    Write-Host 'RLD测试属于独立工程调试入口，不属于正式采集流程。'
    Write-Host '需要本包RC12固件；上一份RC12已刷过则不必重刷。依赖安装不访问下载网站。'
    $resultCode = 0
} catch {
    Write-Host ('安装未完成：' + $_.Exception.Message) -ForegroundColor Red
    Write-Host '请把 offline_setup_logs 中的本次日志提供给助手；日志会保留，不会闪退丢失。'
} finally {
    Write-Host ('安装日志：' + $logFile)
    if ($transcribing) { Stop-Transcript | Out-Null }
}
exit $resultCode
