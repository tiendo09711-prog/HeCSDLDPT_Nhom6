$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
& "$PSScriptRoot/.venv/Scripts/python.exe" -X utf8 mysql_admin.py backup
if ($LASTEXITCODE -ne 0) { throw 'Không sao lưu được MySQL của đề tài.' }
