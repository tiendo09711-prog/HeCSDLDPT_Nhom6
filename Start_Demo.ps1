$ErrorActionPreference = 'Stop'
# Khởi động MySQL của XAMPP nếu cần, sau đó chạy web bằng môi trường Python của dự án.
Set-Location -LiteralPath $PSScriptRoot
& "$PSScriptRoot/.venv/Scripts/python.exe" -B -X utf8 -m scripts.mysql_admin start
if ($LASTEXITCODE -ne 0) {
    throw 'Không khởi động được MySQL của đề tài.'
}
& "$PSScriptRoot/.venv/Scripts/python.exe" -B -X utf8 app.py
