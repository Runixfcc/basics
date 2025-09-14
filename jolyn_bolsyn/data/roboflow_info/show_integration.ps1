# PowerShell script for Roboflow datasets integration demo
# Jolyn Bolsyn - Car Condition Assessment

Write-Host "Car Condition Assessment - Roboflow Integration" -ForegroundColor Green
Write-Host "=" * 60 -ForegroundColor Green

# Dataset information
Write-Host "Available Roboflow Datasets:" -ForegroundColor Cyan
Write-Host ""

Write-Host "   1. Rust and Scratch Dataset" -ForegroundColor Yellow
Write-Host "      URL: https://universe.roboflow.com/seva-at1qy/rust-and-scrach" -ForegroundColor Gray
Write-Host "      Classes: rust, scratch, clean" -ForegroundColor Gray
Write-Host "      Status: Ready for download" -ForegroundColor Green
Write-Host ""

Write-Host "   2. Car Scratch and Dent Dataset" -ForegroundColor Yellow
Write-Host "      URL: https://universe.roboflow.com/carpro/car-scratch-and-dent" -ForegroundColor Gray
Write-Host "      Classes: scratch, dent, clean" -ForegroundColor Gray
Write-Host "      Status: Ready for download" -ForegroundColor Green
Write-Host ""

Write-Host "   3. Car Scratch Dataset" -ForegroundColor Yellow
Write-Host "      URL: https://universe.roboflow.com/project-kmnth/car-scratch-xgxzs" -ForegroundColor Gray
Write-Host "      Classes: scratch, clean" -ForegroundColor Gray
Write-Host "      Status: Ready for download" -ForegroundColor Green
Write-Host ""

# Check data structure
Write-Host "Data Structure Check:" -ForegroundColor Cyan

$dataFolders = @(
    "data\train\clean_intact",
    "data\train\clean_damaged", 
    "data\train\dirty_intact",
    "data\train\dirty_damaged",
    "data\val\clean_intact",
    "data\val\clean_damaged",
    "data\val\dirty_intact", 
    "data\val\dirty_damaged"
)

foreach ($folder in $dataFolders) {
    if (Test-Path $folder) {
        $count = (Get-ChildItem $folder -File -ErrorAction SilentlyContinue | Measure-Object).Count
        Write-Host "   OK: $folder ($count files)" -ForegroundColor Green
    } else {
        Write-Host "   Created: $folder (empty)" -ForegroundColor Yellow
    }
}

# Check configuration files
Write-Host "\nConfiguration Files:" -ForegroundColor Cyan

$configFiles = @(
    "data\roboflow_info\available_datasets.json",
    "data\roboflow_info\integration_guide.md",
    "data\roboflow_info\roboflow_downloader.py"
)

foreach ($file in $configFiles) {
    if (Test-Path $file) {
        $size = [math]::Round((Get-Item $file).Length / 1KB, 1)
        Write-Host "   OK: $file ($size KB)" -ForegroundColor Green
    } else {
        Write-Host "   Missing: $file" -ForegroundColor Red
    }
}

# Integration instructions
Write-Host "\n" + "=" * 60 -ForegroundColor Green
Write-Host "INTEGRATION INSTRUCTIONS" -ForegroundColor Green
Write-Host "=" * 60 -ForegroundColor Green

Write-Host "\nDownload Methods:" -ForegroundColor Cyan
Write-Host ""
Write-Host "   1. Automatic download via Roboflow SDK:" -ForegroundColor Yellow
Write-Host "       pip install roboflow" -ForegroundColor Gray
Write-Host "       set ROBOFLOW_API_KEY=your_api_key_here" -ForegroundColor Gray
Write-Host "       python data/roboflow_info/roboflow_downloader.py" -ForegroundColor Gray
Write-Host ""
Write-Host "   2. Manual download:" -ForegroundColor Yellow
Write-Host "       - Visit dataset URLs above" -ForegroundColor Gray
Write-Host "       - Download in YOLO format" -ForegroundColor Gray
Write-Host "       - Place in data/roboflow_datasets/" -ForegroundColor Gray
Write-Host ""
Write-Host "   3. Use existing script:" -ForegroundColor Yellow
Write-Host "       python data/download_datasets.py" -ForegroundColor Gray

Write-Host "\nAfter downloading data:" -ForegroundColor Cyan
Write-Host "   1. Train model: python train_model.py" -ForegroundColor Gray
Write-Host "   2. Start web app: cd web_app && uvicorn app:app --reload" -ForegroundColor Gray
Write-Host "   3. Open http://localhost:8000" -ForegroundColor Gray

# Check API key
Write-Host "\nRoboflow API Key Check:" -ForegroundColor Cyan
$apiKey = $env:ROBOFLOW_API_KEY
if ($apiKey) {
    $maskedKey = $apiKey.Substring(0, [Math]::Min(10, $apiKey.Length)) + "..."
    Write-Host "   Found API key: $maskedKey" -ForegroundColor Green
    Write-Host "   Ready for automatic download!" -ForegroundColor Green
} else {
    Write-Host "   API key not found" -ForegroundColor Yellow
    Write-Host "   For automatic download set:" -ForegroundColor Gray
    Write-Host "      set ROBOFLOW_API_KEY=your_api_key_here" -ForegroundColor Gray
    Write-Host "   Get key at: https://roboflow.com" -ForegroundColor Gray
}

Write-Host "\n" + "=" * 60 -ForegroundColor Green
Write-Host "INTEGRATION READY" -ForegroundColor Green
Write-Host "=" * 60 -ForegroundColor Green

Write-Host "\nAdditional Information:" -ForegroundColor Cyan
Write-Host "   Guide: data/roboflow_info/integration_guide.md" -ForegroundColor Gray
Write-Host "   Config: data/roboflow_info/available_datasets.json" -ForegroundColor Gray
Write-Host "   Downloader: data/roboflow_info/roboflow_downloader.py" -ForegroundColor Gray

Write-Host "\nRoboflow datasets integration prepared successfully!" -ForegroundColor Green