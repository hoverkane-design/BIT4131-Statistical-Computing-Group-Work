@echo off
title Upload BIT 4131 Repository to GitHub (hoverkane-design)
set "PATH=%PATH%;C:\Users\Alex\AppData\Local\Programs\Git\cmd;C:\Program Files\GitHub CLI"
cd /d "C:\Users\Alex\BIT4131-Statistical-Computing-Group-Work"

echo ============================================================================
echo   BIT 4131 Statistical Computing and Reporting — 1-Click GitHub Uploader
echo ============================================================================
echo.

gh auth status >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [Step 1/2] Logging in to your GitHub account in your browser...
    gh auth login --hostname github.com --git-protocol https --web
)

echo.
echo [Step 2/2] Creating public repository and pushing all 30 files...
gh repo create BIT4131-Statistical-Computing-Group-Work --public --source=. --remote=origin --push

if %ERRORLEVEL% EQU 0 (
    echo.
    echo ============================================================================
    echo   SUCCESS! Your repository is live at:
    echo   https://github.com/hoverkane-design/BIT4131-Statistical-Computing-Group-Work
    echo ============================================================================
    start https://github.com/hoverkane-design/BIT4131-Statistical-Computing-Group-Work
) else (
    echo.
    echo Pushing to existing repository if already created...
    git remote add origin https://github.com/hoverkane-design/BIT4131-Statistical-Computing-Group-Work.git 2>nul
    git push -u origin main
    start https://github.com/hoverkane-design/BIT4131-Statistical-Computing-Group-Work
)

echo.
pause
