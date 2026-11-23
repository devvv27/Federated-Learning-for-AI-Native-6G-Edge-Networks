$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
python .\dashboard_server.py --run-notebook
