# PowerShell скрипт для активации виртуального окружения
# Использование: .\activate.ps1

if (Test-Path "venv\Scripts\Activate.ps1") {
    & .\venv\Scripts\Activate.ps1
    Write-Host "✅ Виртуальное окружение активировано!" -ForegroundColor Green
} else {
    Write-Host "❌ Виртуальное окружение не найдено!" -ForegroundColor Red
    Write-Host "Создайте его командой: python -m venv venv" -ForegroundColor Yellow
}

