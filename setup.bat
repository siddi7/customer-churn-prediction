@echo off
REM Customer Churn Prediction ML Pipeline Setup Script for Windows
REM This script sets up the complete development environment

echo ========================================
echo  Customer Churn Prediction ML Pipeline
echo ========================================
echo.

REM Check if Python is installed
echo [INFO] Checking Python installation...
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH
    echo Please install Python 3.8+ first
    exit /b 1
) else (
    echo [SUCCESS] Python found
)

REM Check if Git is installed
echo [INFO] Checking Git installation...
git --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Git is not installed or not in PATH
    echo Please install Git first
    exit /b 1
) else (
    echo [SUCCESS] Git found
)

REM Create virtual environment
echo [INFO] Setting up virtual environment...
if not exist "venv" (
    python -m venv venv
    echo [SUCCESS] Virtual environment created
) else (
    echo [WARNING] Virtual environment already exists
)

REM Activate virtual environment
echo [INFO] Activating virtual environment...
call venv\Scripts\activate.bat

REM Upgrade pip
echo [INFO] Upgrading pip...
python -m pip install --upgrade pip

REM Install dependencies
echo [INFO] Installing dependencies...
pip install -r requirements.txt
pip install -e ".[dev]"
echo [SUCCESS] Dependencies installed

REM Install pre-commit hooks
echo [INFO] Installing pre-commit hooks...
pre-commit install
echo [SUCCESS] Pre-commit hooks installed

REM Create directories
echo [INFO] Creating project directories...
mkdir data\raw 2>nul
mkdir data\processed 2>nul
mkdir data\features 2>nul
mkdir models\trained 2>nul
mkdir models\artifacts 2>nul
mkdir logs 2>nul
mkdir outputs\models 2>nul
mkdir outputs\evaluation 2>nul
mkdir outputs\results 2>nul
echo [SUCCESS] Project directories created

REM Initialize Git repository
echo [INFO] Setting up Git repository...
if not exist ".git" (
    git init
    echo [SUCCESS] Git repository initialized
) else (
    echo [WARNING] Git repository already exists
)

REM Create sample data
echo [INFO] Creating sample data...
python -c "from churn_prediction.data.data_loader import create_sample_data; create_sample_data('data/raw/sample_churn_data.csv', n_samples=1000); print('Sample data created')"

REM Run tests
echo [INFO] Running initial tests...
python -c "import sys; sys.path.insert(0, 'src'); from churn_prediction import ModelFactory; print('Package imports successfully')"

REM Test pipeline
echo [INFO] Testing ML pipeline...
churn-train test-pipeline

echo.
echo ===========================================
echo  Setup completed successfully!
echo ===========================================
echo.
echo Quick Start Commands:
echo   # Activate virtual environment
echo   venv\Scripts\activate
echo.
echo   # Train models
echo   make train
echo.
echo   # Run tests  
echo   make test
echo.
echo   # Start API server
echo   make serve
echo.
echo Documentation:
echo   - README.md - Project overview
echo   - CONTRIBUTING.md - Development guidelines
echo.
echo [SUCCESS] Happy coding! 🎯

pause