# 拉取远程最新 run 产物到本地 bench/runs/upstream/<run>
param(
  [Parameter(Mandatory=$true)][string]$RunName,
  [Parameter(Mandatory=$true)][string]$RemoteHost,
  [Parameter(Mandatory=$true)][string]$RemoteRoot,
  [string]$IdentityFile
)
$options = @('-o', 'BatchMode=yes')
if ($IdentityFile) { $options += @('-i', $IdentityFile) }
$dst = Join-Path $PSScriptRoot '..\runs\upstream' $RunName
New-Item -ItemType Directory -Force -Path (Join-Path $dst 'analysis') | Out-Null
scp @options "${RemoteHost}:${RemoteRoot}/${RunName}/run_metadata.json" (Join-Path $dst 'run_metadata.json')
scp @options "${RemoteHost}:${RemoteRoot}/${RunName}/analysis/summary.csv" (Join-Path $dst 'analysis\summary.csv')
scp @options "${RemoteHost}:${RemoteRoot}/${RunName}/benchmark.log" (Join-Path $dst 'benchmark.log')
Write-Output "pulled to $dst"
