# Start F1-Predict Frontend
# PowerShell script to run the Vite dev server

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "F1-Predict Frontend Startup" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check if node_modules exists
if (-not (Test-Path "node_modules")) {
    Write-Host "Dependencies not found!" -ForegroundColor Red
    Write-Host "Installing dependencies..." -ForegroundColor Yellow
    
    # Check if bun is available, otherwise use npm
    $bunExists = Get-Command bun -ErrorAction SilentlyContinue
    if ($bunExists) {
        Write-Host "Using Bun..." -ForegroundColor Green
        bun install
    } else {
        Write-Host "Using npm..." -ForegroundColor Green
        npm install
    }
}

# Check if .env exists
if (-not (Test-Path ".env")) {
    Write-Host ""
    Write-Host "WARNING: .env file not found!" -ForegroundColor Yellow
    Write-Host "Copying from .env.example..." -ForegroundColor Yellow
    Copy-Item ".env.example" ".env"
    Write-Host "✓ Created .env file" -ForegroundColor Green
}

# Start the dev server
Write-Host ""
Write-Host "Starting Vite development server..." -ForegroundColor Green
Write-Host "Frontend will be available at: http://localhost:3000" -ForegroundColor Cyan
Write-Host ""
Write-Host "Press Ctrl+C to stop the server" -ForegroundColor Yellow
Write-Host ""

# Run dev server
$bunExists = Get-Command bun -ErrorAction SilentlyContinue
if ($bunExists) {
    bun run dev
} else {
    npm run dev
}
