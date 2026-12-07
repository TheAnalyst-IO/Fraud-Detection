"""
Pytest configuration and shared test fixtures.
"""

import sys
from pathlib import Path

# Ensure root workspace is on python sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
