$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
& "$PSScriptRoot/.venv/Scripts/python.exe" -X utf8 mysql_admin.py start
if ($LASTEXITCODE -ne 0) { throw 'Không khởi động được MySQL của đề tài.' }
& "$PSScriptRoot/.venv/Scripts/python.exe" -X utf8 app.py
