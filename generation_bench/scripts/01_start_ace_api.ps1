# Start ACE-Step REST API on 127.0.0.1:8001
$ErrorActionPreference = "Stop"
$ProjectRoot = "e:\python_project\基于EEG神经标志的音乐风格安抚效应量化研究"
$EnvFile = Join-Path $ProjectRoot "generation_bench\configs\ace_step_local.env"
$Example = Join-Path $ProjectRoot "generation_bench\configs\ace_step_local.env.example"
if (-not (Test-Path $EnvFile)) { Copy-Item $Example $EnvFile }

Get-Content $EnvFile | ForEach-Object {
  if ($_ -match '^\s*#' -or $_ -match '^\s*$') { return }
  $k, $v = $_ -split '=', 2
  [Environment]::SetEnvironmentVariable($k.Trim(), $v.Trim(), "Process")
}

$Py = if ($env:ACESTEP_PYTHON) { $env:ACESTEP_PYTHON } else { "E:\conda_envs\ace_step\python.exe" }
$Code = if ($env:ACESTEP_CODE_ROOT) { $env:ACESTEP_CODE_ROOT } else { "E:\python_project\ACE-Step-1.5" }
$env:PYTHONUTF8 = "1"
$env:ACESTEP_LM_BACKEND = if ($env:ACESTEP_LM_BACKEND) { $env:ACESTEP_LM_BACKEND } else { "pt" }
$env:ACESTEP_USE_FLASH_ATTENTION = "false"

Write-Host "Starting ACE-Step API from $Code"
Write-Host "Checkpoints: $($env:ACESTEP_CHECKPOINTS_DIR)"
Set-Location $Code
& $Py -m acestep.api_server
