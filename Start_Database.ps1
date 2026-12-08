$ErrorActionPreference = 'Stop'
# Chỉ khởi động instance MySQL của đề tài; không mở giao diện web.
Set-Location -LiteralPath $PSScriptRoot
& "$PSScriptRoot/.venv/Scripts/python.exe" -X utf8 mysql_admin.py start
if ($LASTEXITCODE -ne 0) {
    throw 'Không khởi động được MySQL của đề tài.'
}
