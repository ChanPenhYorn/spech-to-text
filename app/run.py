"""
Launcher for the Telegram bot.

Usage:
  python -m app.run
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app.main import main

if __name__ == "__main__":
    main()
