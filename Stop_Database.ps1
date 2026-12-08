$ErrorActionPreference = 'Stop'
# Dừng đúng instance MySQL riêng thông qua công cụ đã kiểm tra cổng và thư mục.
Set-Location -LiteralPath $PSScriptRoot
& "$PSScriptRoot/.venv/Scripts/python.exe" -X utf8 mysql_admin.py stop
if ($LASTEXITCODE -ne 0) {
    throw 'Không dừng được MySQL của đề tài.'
}
