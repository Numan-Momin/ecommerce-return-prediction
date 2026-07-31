# Run the project (PowerShell)
# Usage: from project folder run: .\run_project.ps1

$ErrorActionPreference = 'Stop'
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location $scriptDir

Write-Host "Project folder: $scriptDir"

# Create venv if missing
if (-not (Test-Path .\venv)) {
    Write-Host "Creating virtual environment..."
    python -m venv venv
    .\venv\Scripts\python.exe -m pip install --upgrade pip
    if (Test-Path .\requirements.txt) {
        Write-Host "Installing requirements (this may take a few minutes)..."
        .\venv\Scripts\pip.exe install -r requirements.txt
    }
} else {
    Write-Host "Using existing virtual environment..."
}

# Start Streamlit using venv's python
Write-Host "Starting Streamlit app..."
Start-Process -NoNewWindow -FilePath .\venv\Scripts\python.exe -ArgumentList '-m','streamlit','run','app.py' -WorkingDirectory $scriptDir
Write-Host "Streamlit launched. Open the URL printed by Streamlit in your browser."