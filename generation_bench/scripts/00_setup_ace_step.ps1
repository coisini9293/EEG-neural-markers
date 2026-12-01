# Setup helper: env already cloned from caries; this downloads checkpoints.
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
if (-not (Test-Path "$ProjectRoot\generation_bench")) {
  $ProjectRoot = "e:\python_project\基于EEG神经标志的音乐风格安抚效应量化研究"
}
$EnvFile = Join-Path $ProjectRoot "generation_bench\configs\ace_step_local.env"
$Example = Join-Path $ProjectRoot "generation_bench\configs\ace_step_local.env.example"
if (-not (Test-Path $EnvFile)) {
  Copy-Item $Example $EnvFile
  Write-Host "Created $EnvFile"
}

Get-Content $EnvFile | ForEach-Object {
  if ($_ -match '^\s*#' -or $_ -match '^\s*$') { return }
  $k, $v = $_ -split '=', 2
  [Environment]::SetEnvironmentVariable($k.Trim(), $v.Trim(), "Process")
}

$Checkpoints = $env:ACESTEP_CHECKPOINTS_DIR
if (-not $Checkpoints) { $Checkpoints = "E:\models\ace-step\checkpoints" }
New-Item -ItemType Directory -Force -Path $Checkpoints | Out-Null

$Py = if ($env:ACESTEP_PYTHON) { $env:ACESTEP_PYTHON } else { "E:\conda_envs\ace_step\python.exe" }
$Code = if ($env:ACESTEP_CODE_ROOT) { $env:ACESTEP_CODE_ROOT } else { "E:\python_project\ACE-Step-1.5" }
$env:PYTHONUTF8 = "1"
$env:ACESTEP_CHECKPOINTS_DIR = $Checkpoints
$env:ACESTEP_DOWNLOAD_SOURCE = if ($env:ACESTEP_DOWNLOAD_SOURCE) { $env:ACESTEP_DOWNLOAD_SOURCE } else { "modelscope" }

Write-Host "Downloading Ace-Step1.5 main pack into $Checkpoints ..."
Set-Location $Code
& $Py -m acestep.model_downloader --download-source modelscope
if ($LASTEXITCODE -ne 0) {
  Write-Host "ModelScope failed; retry HuggingFace"
  & $Py -m acestep.model_downloader --download-source huggingface
}
Write-Host "Setup download finished with exit $LASTEXITCODE"
