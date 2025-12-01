# Fix TensorFlow DLL Error on Windows

## Problem
TensorFlow needs Visual C++ Redistributables to run on Windows.

## Solution (Choose One)

### Option 1: Download and Install (Recommended - 2 minutes)
1. Download: https://aka.ms/vs/17/release/vc_redist.x64.exe
2. Run the installer
3. Restart your terminal/PowerShell
4. Run: `.\venv\Scripts\Activate.ps1` then `python train.py`

### Option 2: Use Windows Package Manager (if you have winget)
Run in PowerShell (as Administrator):
```powershell
winget install Microsoft.VCRedist.2015+.x64
```

### Option 3: Check if already installed
1. Open "Add or Remove Programs" in Windows Settings
2. Search for "Microsoft Visual C++"
3. If you see "Microsoft Visual C++ 2015-2022 Redistributable (x64)", you're good!
4. If not, use Option 1 above

## After Installing
1. Close and reopen your terminal
2. Activate venv: `.\venv\Scripts\Activate.ps1`
3. Test: `python -c "import tensorflow as tf; print(tf.__version__)"`
4. If it prints a version number, you're ready to train!


