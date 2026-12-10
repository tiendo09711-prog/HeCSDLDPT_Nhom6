$ErrorActionPreference = 'Stop'
# Khởi động MySQL của XAMPP theo cấu hình dự án; không mở giao diện web.
Set-Location -LiteralPath $PSScriptRoot
& "$PSScriptRoot/.venv/Scripts/python.exe" -B -X utf8 -m scripts.mysql_admin start
if ($LASTEXITCODE -ne 0) {
    throw 'Không khởi động được MySQL của đề tài.'
}
