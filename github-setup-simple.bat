@echo off
REM Simplified GitHub Setup for Windows

set REPO_NAME=customer-churn-prediction

echo ============================================
echo  AUTOMATED GITHUB SETUP
echo ============================================

REM Check prerequisites
gh --version >nul 2>&1 || (echo [ERROR] GitHub CLI not found & exit /b 1)
gh auth status >nul 2>&1 || (echo [ERROR] Not authenticated with GitHub CLI & exit /b 1)

REM Create repository
echo [INFO] Creating GitHub repository...
gh repo create "%REPO_NAME%" --public --description "Industry-level ML Pipeline with MLOps" --enable-issues

REM Setup git
echo [INFO] Setting up git repository...
if not exist ".git" git init
for /f "tokens=*" %%i in ('gh api user --jq ".login"') do set USERNAME=%%i
git remote add origin https://github.com/!USERNAME!/!REPO_NAME!.git 2>nul || git remote set-url origin https://github.com/!USERNAME!/!REPO_NAME!.git

REM Commit and push
echo [INFO] Pushing code to GitHub...
git add .
git commit -m "feat: complete industry-level ML pipeline with comprehensive CI/CD"
git branch -M main
git push -u origin main

REM Configure repository
echo [INFO] Configuring repository settings...
gh repo edit "!USERNAME!/!REPO_NAME!" --enable-issues --enable-projects --add-topic "machine-learning" --add-topic "mlops"

REM Create environments
echo [INFO] Creating environments...
gh api repos/"!USERNAME!"/"!REPO_NAME!"/environments/staging --method PUT --field wait_timer=0
gh api repos/"!USERNAME!"/"!REPO_NAME!"/environments/production --method PUT --field wait_timer=0
gh api repos/"!USERNAME!"/"!REPO_NAME!"/environments/training --method PUT --field wait_timer=0

echo [SUCCESS] Setup complete! Repository: https://github.com/!USERNAME!/!REPO_NAME!
pause