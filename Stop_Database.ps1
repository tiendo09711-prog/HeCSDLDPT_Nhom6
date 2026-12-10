$ErrorActionPreference = 'Stop'
# Dừng MySQL của XAMPP sau khi kiểm tra đúng cổng và thư mục dữ liệu.
Set-Location -LiteralPath $PSScriptRoot
& "$PSScriptRoot/.venv/Scripts/python.exe" -B -X utf8 -m scripts.mysql_admin stop
if ($LASTEXITCODE -ne 0) {
    throw 'Không dừng được MySQL của đề tài.'
}
