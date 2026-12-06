$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
& "$PSScriptRoot/.venv/Scripts/python.exe" -X utf8 mysql_admin.py stop
if ($LASTEXITCODE -ne 0) { throw 'Không dừng được MySQL của đề tài.' }
