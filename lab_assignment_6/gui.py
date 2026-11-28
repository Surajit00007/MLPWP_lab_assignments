"""
=============================================================================
gui.py - Entry Point for Face Recognition Desktop GUI
=============================================================================
Launches the unified Tkinter application implemented in app.py.
=============================================================================
"""

import os
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_venv_pkgs = os.path.join(CURRENT_DIR, "venv", "Lib", "site-packages")
if os.path.exists(_venv_pkgs) and _venv_pkgs not in sys.path:
    sys.path.insert(0, _venv_pkgs)

from app import main

if __name__ == "__main__":
    main()
