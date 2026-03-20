"""
build_exe.py
------------
Run this script to compile DeepFake Detector PRO into a standalone Windows .exe
that can be shared with anyone (no Python installation required).

Dependencies:
    pip install pyinstaller

Usage:
    python build_exe.py
"""

import os
import subprocess
import shutil

print("=== DeepFake Detector PRO Packager ===")

# 1. Install PyInstaller if missing
try:
    import PyInstaller
except ImportError:
    print("Installing PyInstaller...")
    subprocess.check_call(["pip", "install", "pyinstaller"])

# 2. Collect exact paths for hidden imports and data files
import customtkinter
import insightface

ctk_path = os.path.dirname(customtkinter.__file__)
insight_path = os.path.dirname(insightface.__file__)

# PyInstaller command
cmd = [
    "pyinstaller",
    "--noconfirm",
    "--onedir",            # Directory mode is much faster to launch than single-file
    "--windowed",          # Hide console window (GUI only)
    "--name=DeepFakeDetector",
    # Include CustomTkinter assets
    f'--add-data="{ctk_path}{os.pathsep}customtkinter/"',
    # Include InsightFace models and assets
    f'--add-data="{insight_path}{os.pathsep}insightface/"',
    # Hidden imports that PyInstaller might miss dynamically
    "--hidden-import=timm",
    "--hidden-import=torchvision",
    "--hidden-import=huggingface_hub",
    "--hidden-import=av",
    "--hidden-import=cv2",
    "--hidden-import=numpy",
    "--hidden-import=PIL",
    "--hidden-import=matplotlib",
    "app.py"
]

print("\nRunning PyInstaller...")
print("Command:", " ".join(cmd))
subprocess.run(cmd, check=True)

print("\n=== BUILD COMPLETE ===")
print(r"Your app is in the 'dist\DeepFakeDetector' folder.")
print("To share it, zip the 'DeepFakeDetector' folder and send it to your friends.")
print("They just need to double-click 'DeepFakeDetector.exe' inside it!")
