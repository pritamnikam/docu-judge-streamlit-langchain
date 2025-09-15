#!/usr/bin/env python3
"""
LLM Judge - Main Entry Point
"""

import os
import sys
from pathlib import Path

# Add the project root to the Python path
project_root = str(Path(__file__).parent.absolute())
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Now import the main application
from app.main import main

if __name__ == "__main__":
    main()
