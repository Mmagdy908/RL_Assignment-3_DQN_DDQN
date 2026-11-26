$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..\..
& C:\Users\Mmagd\.local\bin\uv.exe run python scripts/wandb_quickstart.py --mode offline
& C:\Users\Mmagd\.local\bin\uv.exe run pytest tests/test_env_setup.py
