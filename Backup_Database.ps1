$ErrorActionPreference = 'Stop'
# Xuất bản sao lưu nén và manifest kiểm hash, không thay đổi dữ liệu nguồn.
Set-Location -LiteralPath $PSScriptRoot
& "$PSScriptRoot/.venv/Scripts/python.exe" -B -X utf8 -m scripts.mysql_admin backup
if ($LASTEXITCODE -ne 0) {
    throw 'Không sao lưu được MySQL của đề tài.'
}
