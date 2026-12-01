$ErrorActionPreference = "Stop"
$ProjectRoot = "E:\python_project\基于EEG神经标志的音乐风格安抚效应量化研究"
$EnvFile = Join-Path $ProjectRoot "generation_bench\configs\ace_step_local.env"
Get-Content -LiteralPath $EnvFile | ForEach-Object {
  if ($_ -match "^\s*#" -or $_ -match "^\s*$") { return }
  $parts = $_ -split "=", 2
  if ($parts.Length -eq 2) {
    [Environment]::SetEnvironmentVariable($parts[0].Trim(), $parts[1].Trim(), "Process")
  }
}
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$env:ACESTEP_INIT_LLM = "false"
$env:ACESTEP_OFFLOAD_TO_CPU = "true"
$env:ACESTEP_LM_BACKEND = "pt"
$env:ACESTEP_USE_FLASH_ATTENTION = "false"
$Py = "E:\conda_envs\ace_step\python.exe"
$Script = Join-Path $ProjectRoot "ace_step\scripts\expa_generate_server.py"
$LogDir = Join-Path $ProjectRoot "ace_step\logs"
Write-Host "Starting generate server unbuffered"
Set-Location -LiteralPath "E:\python_project\ACE-Step-1.5"
& $Py -u (Join-Path $ProjectRoot "ace_step\scripts\start_generate_server_wrap.py")
